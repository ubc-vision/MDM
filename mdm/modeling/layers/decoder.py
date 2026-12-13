import fvcore.nn.weight_init as weight_init

import torch
from torch import nn
from torch.nn import functional as F
from torch.amp import autocast

from detectron2.layers import Conv2d, batched_nms
from detectron2.utils.registry import Registry
from detectron2.structures import Boxes, pairwise_iou
from detectron2.utils.comm import get_world_size

import mdm.modeling.layers.utils.utils as utils
from mdm.modeling.layers.ops.modules import MSDeformAttn
from mdm.modeling.layers.utils.box_ops import box_xyxy_to_cxcywh, box_cxcywh_to_xyxy
from mdm.modeling.layers.criterion import build_criterion
from mdm.modeling.layers.utils.misc import is_dist_avail_and_initialized
from mdm.modeling.layers.diffusion import build_schedule

DECODER_REGISTRY = Registry("DECODER_REGISTRY")
DECODER_LAYER_REGISTRY = Registry("DECODER_LAYER_REGISTRY")

ROLES = ('subject', 'object', 'predicate')


def build_decoder(cfg, **kwargs):
    return DECODER_REGISTRY.get(cfg.MODEL.DECODER.NAME)(cfg, **kwargs)


def build_decoder_layer(cfg):
    return DECODER_LAYER_REGISTRY.get(cfg.MODEL.DECODER.LAYER)(cfg)


class DiffusionDecoderBase(nn.Module):
    def __init__(self, cfg, input_shape):
        super().__init__()
        # Transformer decoder parameters
        self.noise_scale = cfg.MODEL.DECODER.DN_NOISE_SCALE
        self.dn_num = cfg.MODEL.DECODER.DN_NUM
        self.num_heads = cfg.MODEL.DECODER.NHEADS
        self.num_layers = cfg.MODEL.DECODER.NUM_LAYERS
        self.num_feature_levels = cfg.MODEL.ENCODER.TOTAL_NUM_FEATURE_LEVELS
        self.num_queries = cfg.MODEL.DECODER.NUM_QUERIES
        self.hidden_dim = cfg.MODEL.DECODER.HIDDEN_DIM
        self.num_classes = cfg.MODEL.DECODER.NUM_CLASSES
        self.num_relation_classes = cfg.MODEL.DECODER.NUM_RELATION_CLASSES
        self.mask_on = cfg.MODEL.MASK_ON
        self.in_channels = cfg.MODEL.ENCODER.HIDDEN_DIM
        self.mask_target_size = cfg.MODEL.DECODER.MASK_TARGET_SIZE
        self.use_image_features = cfg.MODEL.DECODER.USE_IMAGE_FEATURES
        self.input_shape = input_shape

        # Diffusion parameters
        self.box_schedule = build_schedule(cfg.MODEL.DIFFUSION.PARAMETERS.BOX)
        self.label_schedule = build_schedule(cfg.MODEL.DIFFUSION.PARAMETERS.LABEL)
        if self.mask_on:
            self.mask_schedule = build_schedule(cfg.MODEL.DIFFUSION.PARAMETERS.MASK)

        # Learnable layers
        self._define_learnable_layers(cfg)

        # Proposal Matcher
        self.test_nms_thresh = cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST

        # Criterion
        self.criterion = build_criterion(cfg)

        self._reset_parameters()
        self._zero_parameters()

    def _define_learnable_layers(self, cfg):
        raise NotImplementedError

    def _define_encoder_layers(self):
        self.enc_output = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.enc_output_norm = nn.LayerNorm(self.hidden_dim)
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if self.in_channels != self.hidden_dim:
                self.input_proj.append(Conv2d(self.in_channels, self.hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())

    def _define_time_embedding(self):
        self.time_mlp = nn.Sequential(
            utils.SinusoidalTimeEmbeddings(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim * 4),
            nn.GELU(),
            nn.Linear(self.hidden_dim * 4, self.hidden_dim * 4),
        )
        self.modality_embedding = nn.Embedding(3, self.hidden_dim) if self.mask_on else nn.Embedding(2, self.hidden_dim)

    def _timestep_projection(self):
        return nn.Sequential(nn.SiLU(), nn.Linear(self.hidden_dim * 4, self.hidden_dim))

    def _time_conditioner(self):
        return nn.ModuleList([nn.Sequential(nn.SiLU(), nn.Linear(self.hidden_dim * 4, self.hidden_dim * 9)) for _ in range(self.num_layers)])

    def _tgt_encoder(self):
        return utils.MLP(self.hidden_dim * 4, self.hidden_dim * 2, self.hidden_dim * 2, 3)

    def _mlp(self, in_dim):
        return utils.MLP(in_dim, self.hidden_dim, self.hidden_dim, 3)

    def _zero_parameters(self):
        for key in self.time_conditioner:
            for layer in self.time_conditioner[key]:
                nn.init.constant_(layer[-1].weight.data, 0)
                nn.init.constant_(layer[-1].bias.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)
        nn.init.normal_(self.class_embed.weight.data, std=0.01)
        nn.init.constant_(self.class_embed.bias.data, 0)

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def process_encoder_features(self, encoder_features):
        x, mask_features, masks = encoder_features
        assert len(x) == self.num_feature_levels
        masks = [torch.zeros((src.size(0), src.size(2), src.size(3)), device=src.device, dtype=torch.bool) for src in x]
        src_unflatten = []
        src_flatten = []
        mask_flatten = []
        spatial_shapes = []
        for i in range(self.num_feature_levels):
            idx = self.num_feature_levels - 1 - i
            src = self.input_proj[idx](x[idx])
            spatial_shapes.append(x[idx].shape[-2:])
            src_unflatten.append(src)
            src_flatten.append(src.flatten(2).transpose(1, 2))
            mask_flatten.append(masks[idx].flatten(1))
        src_flatten = torch.cat(src_flatten, 1)  # bs, \sum{hxw}, c
        mask_flatten = torch.cat(mask_flatten, 1)  # bs, \sum{hxw}
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)

        src_flatten = self.enc_output_norm(self.enc_output(src_flatten))
        return src_flatten, mask_flatten, spatial_shapes, level_start_index, valid_ratios, src_unflatten[::-1]

    def gen_encoder_output_proposals(self, memory, memory_padding_mask, spatial_shapes):
        # Input:
        #     - memory: bs, \sum{hw}, d_model
        #     - memory_padding_mask: bs, \sum{hw}
        #     - spatial_shapes: nlevel, 2
        # Output:
        #     - output_memory: bs, \sum{hw}, d_model
        #     - output_proposals: bs, \sum{hw}, 4
        N_, S_, C_ = memory.shape
        proposals = []
        _cur = 0
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            mask_flatten_ = memory_padding_mask[:, _cur:(_cur + H_ * W_)].view(N_, H_, W_, 1)
            valid_H = torch.sum(~mask_flatten_[:, :, 0, 0], 1)
            valid_W = torch.sum(~mask_flatten_[:, 0, :, 0], 1)

            grid_y, grid_x = torch.meshgrid(torch.linspace(0, H_ - 1, H_, dtype=torch.float32, device=memory.device),
                                            torch.linspace(0, W_ - 1, W_, dtype=torch.float32, device=memory.device))
            grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)

            scale = torch.cat([valid_W.unsqueeze(-1), valid_H.unsqueeze(-1)], 1).view(N_, 1, 1, 2)
            grid = (grid.unsqueeze(0).expand(N_, -1, -1, -1) + 0.5) / scale
            wh = torch.ones_like(grid) * 0.05 * (2.0 ** lvl)
            proposal = torch.cat((grid, wh), -1).view(N_, -1, 4)
            proposals.append(proposal)
            _cur += (H_ * W_)
        output_proposals = torch.cat(proposals, 1)
        output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), float('inf'))
        output_proposals = output_proposals.masked_fill(~output_proposals_valid, float('inf'))

        output_memory = memory
        output_memory = output_memory.masked_fill(memory_padding_mask.unsqueeze(-1), float(0))
        output_memory = output_memory.masked_fill(~output_proposals_valid, float(0))
        return output_memory, output_proposals

    @autocast('cuda', enabled=False)
    def forward(self, encoder_features, targets=None, image_sizes=None):
        # image_sizes is accepted for the callers and is not used
        processed_encoder_features = self.process_encoder_features(encoder_features)
        mask_features = encoder_features[1]

        src_flatten, mask_flatten, spatial_shapes, level_start_index, valid_ratios, src_unflatten = processed_encoder_features
        output_memory, output_proposals = self.gen_encoder_output_proposals(src_flatten, mask_flatten, spatial_shapes)
        output_proposals = output_proposals.sigmoid()
        processed_encoder_features = (src_flatten, mask_flatten, spatial_shapes, level_start_index, valid_ratios, src_unflatten, output_memory, output_proposals)

        if self.training:
            return self.run_train([processed_encoder_features, mask_features], targets)
        if self.box_schedule.sample_steps < 1:
            raise ValueError("Inference needs at least one box sample step. The label and mask stages are skipped by giving them 0 sample steps.")
        if self.box_schedule.sample_steps > 1 and src_flatten.shape[0] > 1:
            raise ValueError("Inference with a batch size above 1 is only supported when the box schedule uses a single sample step.")
        return self.run_inference([processed_encoder_features, mask_features])

    @torch.no_grad()
    def get_features_for_box(self, output_memory, output_proposals, boxes):
        # Compute distances between boxes and proposal centers
        proposal_centers = output_proposals[..., :2]
        box_centers = boxes[..., :2]
        dists = torch.cdist(box_centers, proposal_centers, p=2)
        # Find the index of the closest proposal for each box
        closest_indices = dists.argmin(-1)

        # Gather the features corresponding to the closest proposals
        tgt = torch.gather(output_memory, 1, closest_indices.unsqueeze(-1).expand(-1, -1, output_memory.size(-1)))
        return tgt

    def get_sine_embed_for_box(self, boxes, valid_ratios):
        boxes_input = boxes[:, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[None, :]  # nq, bs, nlevel, 4
        query_sine_embed = utils.gen_sineembed_for_position(boxes_input[:, :, 0, :])  # nq, bs, 256*2
        return query_sine_embed

    @staticmethod
    def _blend_self_condition(features, weight, like):
        return (features * weight) + ((1 - weight) * torch.zeros_like(like))

    @staticmethod
    def _kept_logits(stage_outputs, keep):
        # stage_outputs lists the (bs, nq, ...) logits of every sampling step of a stage. keep indexes their concatenation over the
        # steps (the queries that box_renewal selected), None means the last step
        if keep is None:
            return stage_outputs[-1]
        return torch.cat(stage_outputs, dim=1)[0][keep].unsqueeze(0)

    @staticmethod
    def _timesteps(schedule, device):
        grid = torch.linspace(1.0, 0.0, schedule.sample_steps + 1, device=device)
        return zip(grid[:-1], grid[1:])

    @staticmethod
    def _finalize_losses(loss_dict, drop, suffix):
        for key in drop:
            loss_dict.pop(key, None)
        return {k + suffix: v for k, v in loss_dict.items()}

    @staticmethod
    def _count_gts(targets, key, device):
        # Get number of GT instances across all batch elements
        num_gts = sum(len(t[key]) for t in targets)
        num_gts = torch.as_tensor(
            [num_gts], dtype=torch.float, device=device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_gts)
        return torch.clamp(num_gts / get_world_size(), min=1).item()

    def _jitter_boxes(self, boxes_xywh):
        diff = torch.zeros_like(boxes_xywh)
        diff[:, :2] = boxes_xywh[:, 2:] / 2
        diff[:, 2:] = boxes_xywh[:, 2:]
        offset = torch.mul((torch.rand_like(boxes_xywh) * 2 - 1.0), diff)
        return (boxes_xywh + offset * self.noise_scale).clamp(min=0.0, max=1.0)

    def _replace_unmatched_boxes(self, proposal_boxes, gt_boxes_xyxy):
        # Replace input boxes with jittered GT boxes for unmatched GT boxes
        match_ious = pairwise_iou(Boxes(gt_boxes_xyxy), Boxes(box_cxcywh_to_xyxy(proposal_boxes))).diag()
        not_positive_instance = (match_ious < 1e-2)
        if not_positive_instance.any():
            unmatched_gt_boxes = box_xyxy_to_cxcywh(gt_boxes_xyxy[not_positive_instance])
            proposal_boxes[not_positive_instance] = self._jitter_boxes(unmatched_gt_boxes)

    def _denoise_with_self_conditioning(self, schedule, noisy_input, ts_embed, encoder_outputs, mode, attn_mask=None):
        self_condition = None
        if torch.rand(1).item() < schedule.self_conditioning_prob:
            with torch.no_grad():
                outputs = self.denoise(noisy_input, ts_embed, self_condition, encoder_outputs, mode=mode, attn_mask=attn_mask)
                self_condition = self._self_condition_from(outputs)
        return self.denoise(noisy_input, ts_embed, self_condition, encoder_outputs, mode=mode, attn_mask=attn_mask)

    def _matched_and_dn_losses(self, preds, targets, num_gts, dn_matched_indices, stage, drop):
        # preds maps each criterion key to a list over decoder layers of (bs, num_queries + dn, ...) tensors
        losses = {}
        for pred_idx in range(len(next(iter(preds.values())))):
            matched = {k: v[pred_idx][:, :self.num_queries] for k, v in preds.items()}
            loss_matched_dict, matched_indices = self.criterion(matched, targets, num_gts, return_indices=True)
            loss_matched_dict = self._finalize_losses(loss_matched_dict, drop, f'_{stage}_matched_{pred_idx}')

            dn = {k: v[pred_idx][:, self.num_queries:] for k, v in preds.items()}
            loss_dn_dict = self.criterion(dn, targets, self.dn_num * len(dn_matched_indices), indices=dn_matched_indices)
            loss_dn_dict = self._finalize_losses(loss_dn_dict, drop, f'_{stage}_dn_{pred_idx}')

            losses.update(loss_matched_dict)
            losses.update(loss_dn_dict)
        return losses, matched_indices


class InstanceDiffusionDecoder(DiffusionDecoderBase):
    # Shared by the detection and segmentation decoders
    def _self_condition_from(self, outputs):
        raise NotImplementedError

    def _define_learnable_layers(self, cfg):
        query_dim = 4

        # Encoder Layers
        self._define_encoder_layers()

        # Decoder Layers
        self.decoder_norm = nn.LayerNorm(self.hidden_dim)
        layer = build_decoder_layer(cfg)
        self.layers = utils.get_clones(layer, self.num_layers)
        self.ref_point_head = utils.MLP(query_dim // 2 * self.hidden_dim, self.hidden_dim, self.hidden_dim, 2)

        # Prediction Layers
        self.bbox_embed = utils.MLP(self.hidden_dim, self.hidden_dim, 4, 3)
        self.class_embed = nn.Linear(self.hidden_dim, self.num_classes)
        self.mask_embed = utils.MLP(self.hidden_dim, self.hidden_dim, self.in_channels, 3)

        # Diffusion Layers
        self._define_time_embedding()
        self.noisy_input_encoder = nn.ModuleDict({
            'box': utils.FourierBoxEncoder(out_dim=self.hidden_dim),
            'label': utils.MLP(self.num_classes, self.hidden_dim, self.hidden_dim, 3),
        })
        self.self_condition_input_encoder = nn.ModuleDict({
            'box': utils.FourierBoxEncoder(out_dim=self.hidden_dim),
            'label': utils.MLP(self.num_classes, self.hidden_dim, self.hidden_dim, 3),
        })
        self.prev_input_encoder = nn.ModuleDict({
            'box': utils.FourierBoxEncoder(out_dim=self.hidden_dim),
        })
        self.input_timestep_conditioner = nn.ModuleDict({
            'box': self._timestep_projection(),
            'label': self._timestep_projection(),
        })
        self.time_conditioner = nn.ModuleDict({
            'box': self._time_conditioner(),
            'label': self._time_conditioner(),
        })
        self.input_tgt_encoder = nn.ModuleDict({
            'box': self._tgt_encoder(),
            'label': self._tgt_encoder(),
        })

        num_self_feats = 2 + int(self.mask_on) + int(self.use_image_features)
        self.self_conditioning_projection = nn.ModuleDict({
            'box': self._mlp(self.hidden_dim * num_self_feats),
            'label': self._mlp(self.hidden_dim * num_self_feats),
        })
        if self.use_image_features:
            self.prev_conditioning_projection = nn.ModuleDict({
                'box': self._mlp(self.hidden_dim),
                'label': self._mlp(self.hidden_dim * 2),
            })
        else:
            self.prev_conditioning_projection = nn.ModuleDict({
                'label': self._mlp(self.hidden_dim),
            })

        self.input_norm = nn.LayerNorm(self.hidden_dim)

    @torch.no_grad()
    def get_dn_inputs(self, targets, num_queries, return_masks=False, mask_shape=None):
        indexer_nums = torch.arange(self.dn_num).to(targets[0]['boxes_xywh'].device)
        all_jitter_boxes, all_gt_boxes, all_gt_labels, all_gt_masks_interpolate, all_attn_mask, all_gt_idxs = [], [], [], [], [], []
        for target in targets:
            gt_boxes = target['boxes_xywh']
            gt_labels = target['labels']
            reset_gt_idxs = False
            if gt_boxes.shape[0] == 0:
                # add dummy box and label
                gt_boxes = torch.zeros((1, 4), device=gt_boxes.device)
                gt_labels = torch.zeros((1,), device=gt_labels.device).long() + self.num_classes
                reset_gt_idxs = True

            indexer = indexer_nums % gt_boxes.shape[0]
            gt_idxs = indexer_nums, indexer

            if reset_gt_idxs:
                gt_idxs = torch.as_tensor([], dtype=torch.int64).to(gt_labels.device), torch.as_tensor([], dtype=torch.int64).to(gt_labels.device)

            gt_boxes_repeat = gt_boxes[indexer]
            gt_label_repeat = gt_labels[indexer]
            if return_masks:
                gt_masks_interpolate = target['bitmasks_interpolated']
                if reset_gt_idxs:
                    gt_masks_interpolate = torch.zeros((1, mask_shape[0], mask_shape[1]), device=gt_masks_interpolate.device)
                gt_masks_interpolate_repeat = gt_masks_interpolate[indexer]

            # Create positive examples
            # Jitter boxes such that IoU is high
            jitter_boxes_xywh = self._jitter_boxes(gt_boxes_repeat)

            # Create attention mask
            attn_mask = torch.zeros(num_queries + jitter_boxes_xywh.shape[0], num_queries + jitter_boxes_xywh.shape[0], device=jitter_boxes_xywh.device, dtype=torch.bool)
            # Match query cannot see reconstruct
            attn_mask[:num_queries, num_queries:] = True
            # reconstruct cannot see each other

            blocks = indexer_nums // gt_boxes.shape[0]
            sub_attn_mask = (blocks.unsqueeze(-2) != blocks.unsqueeze(-1))
            attn_mask[num_queries:, num_queries:] = sub_attn_mask
            all_jitter_boxes.append(jitter_boxes_xywh)
            all_gt_boxes.append(gt_boxes_repeat)
            all_gt_labels.append(gt_label_repeat)
            all_attn_mask.append(attn_mask)
            all_gt_idxs.append(gt_idxs)
            if return_masks:
                all_gt_masks_interpolate.append(gt_masks_interpolate_repeat)

        attn_mask = torch.repeat_interleave(torch.stack(all_attn_mask), self.num_heads, dim=0)
        if return_masks:
            return torch.stack(all_jitter_boxes), torch.stack(all_gt_boxes), torch.stack(all_gt_labels), torch.stack(all_gt_masks_interpolate), attn_mask, all_gt_idxs
        else:
            return torch.stack(all_jitter_boxes), torch.stack(all_gt_boxes), torch.stack(all_gt_labels), attn_mask, all_gt_idxs

    @torch.no_grad()
    def replace_boxes(self, targets, input_boxes, input_matched_indices):
        output_boxes = []
        for idx, target in enumerate(targets):
            curr_matched_gt_idxs = input_matched_indices[idx]
            proposal_boxes = input_boxes[idx][curr_matched_gt_idxs[0]]
            gt_boxes = target['boxes_xyxy'][curr_matched_gt_idxs[1]]
            output_box = input_boxes[idx].clone()

            # Get matched index corresponding to unmatched GT boxes
            self._replace_unmatched_boxes(proposal_boxes, gt_boxes)
            output_box[curr_matched_gt_idxs[0]] = proposal_boxes.clone()
            output_boxes.append(output_box)

        return torch.stack(output_boxes)

    def _replace_input_boxes(self, targets, prev_input_boxes, input_matched_indices):
        if not self.label_schedule.replace_input_box:
            raise ValueError("Currently only support replacing input boxes with jittered GT boxes for unmatched GT boxes. Set replace_input_box to True in config.")
        input_boxes = self.replace_boxes(targets, prev_input_boxes.clone(), input_matched_indices)

        # Get GT boxes for diffusion
        gt_labels, gt_boxes = utils.replace_input_with_gt_boxes(targets, input_boxes, input_matched_indices, self.num_classes)
        return input_boxes, gt_labels, gt_boxes

    def _noisy_label_inputs(self, input_boxes, dn_boxes, gt_labels, gt_dn_labels, device):
        # Combine inputs
        input_boxes = torch.cat([input_boxes, dn_boxes], dim=1)
        gt_labels_onehot = F.one_hot(gt_labels, num_classes=self.num_classes + 1)[..., :self.num_classes].float()
        gt_dn_labels_onehot = F.one_hot(gt_dn_labels, num_classes=self.num_classes + 1)[..., :self.num_classes].float()

        # Apply noise to GT labels
        # Sample random timesteps for each batch element
        t = torch.rand((gt_labels.shape[0],), device=device)
        noisy_labels = self.label_schedule.q_sample(gt_labels_onehot, t)
        dn_noisy_labels = self.label_schedule.q_sample(gt_dn_labels_onehot, t)
        noisy_labels = torch.cat([noisy_labels, dn_noisy_labels], dim=1)
        ts_embed = self.time_mlp(t)
        return input_boxes, noisy_labels, ts_embed

    def _decode(self, tgt, boxes, condition_features, ts_embed, encoder_outputs, mode, attn_mask):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten, mask_flatten, spatial_shapes, level_start_index, valid_ratios, src_unflatten, output_memory, output_proposals = processed_encoder_features

        # Timestep
        timestep_conditioning = self.input_timestep_conditioner[mode](ts_embed)
        timestep_conditioning = timestep_conditioning.unsqueeze(1).expand_as(tgt)
        condition_features.append(timestep_conditioning)

        condition_features = torch.cat(condition_features, -1)
        condition_features_scale, condition_features_shift = self.input_tgt_encoder[mode](condition_features).chunk(2, dim=-1)
        tgt = (tgt * (1 + condition_features_scale)) + condition_features_shift
        tgt = self.input_norm(tgt)

        tgt = tgt.transpose(0, 1)  # bs, nq, d_model -> nq, bs, d_model
        boxes = boxes.transpose(0, 1)  # bs, nq, 4 -> nq, bs, 4
        src_flatten = src_flatten.transpose(0, 1)  # bs, hw, d_model -> hw, bs, d_model
        ts_embed = ts_embed.unsqueeze(0)

        predicted_boxes, predicted_labels, predicted_masks = [], [], []
        for layer_idx in range(self.num_layers):
            input_boxes = boxes.detach()
            boxes_input = input_boxes[:, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[None, :]  # nq, bs, nlevel, 4
            query_sine_embed = self.get_sine_embed_for_box(input_boxes, valid_ratios)  # nq, bs, 256*2
            query_pos = self.ref_point_head(query_sine_embed)  # nq, bs, 256

            # Time conditioning
            conditioning = self.time_conditioner[mode][layer_idx](ts_embed)

            # Run decoder
            tgt = self.layers[layer_idx](
                tgt=tgt,
                tgt_query_pos=query_pos,
                tgt_query_sine_embed=query_sine_embed,
                tgt_key_padding_mask=None,
                tgt_reference_points=boxes_input,
                memory=src_flatten,
                memory_key_padding_mask=mask_flatten,
                memory_level_start_index=level_start_index,
                memory_spatial_shapes=spatial_shapes,
                memory_pos=None,
                self_attn_mask=attn_mask,
                cross_attn_mask=None,
                time_conditioning=conditioning,
            )

            tgt = self.decoder_norm(tgt)
            predicted_box = (self.bbox_embed(tgt) + utils.inverse_sigmoid(boxes)).sigmoid()
            predicted_label = self.class_embed(tgt)
            mask_embed = self.mask_embed(tgt)
            predicted_mask = torch.einsum("bqc,bchw->bqhw", mask_embed.transpose(0, 1), mask_features)
            boxes = predicted_box

            predicted_boxes.append(predicted_box.transpose(0, 1))
            predicted_labels.append(predicted_label.transpose(0, 1))
            predicted_masks.append(predicted_mask)

        return predicted_boxes, predicted_labels, predicted_masks

    def _encode_noisy_input(self, mode, noisy_input, output_memory, output_proposals):
        # Returns the boxes, the target embedding, the previous-stage conditioning and the modality embedding
        if mode == 'box':
            boxes = noisy_input
            tgt = self.noisy_input_encoder['box'](boxes)
            if self.use_image_features:
                prev_input_image_features = self.get_features_for_box(output_memory, output_proposals, boxes)
                prev_conditioning = self.prev_conditioning_projection['box'](prev_input_image_features)
            else:
                prev_conditioning = torch.zeros_like(tgt)
            modality_embed = self.modality_embedding.weight[0][None, None].expand(boxes.size(0), boxes.size(1), -1)
        else:
            boxes, label = noisy_input
            tgt = self.noisy_input_encoder['label'](label)
            prev_input_box_features = self.prev_input_encoder['box'](boxes)
            if self.use_image_features:
                prev_input_image_features = self.get_features_for_box(output_memory, output_proposals, boxes)
                prev_conditioning = self.prev_conditioning_projection['label'](torch.cat([prev_input_box_features, prev_input_image_features], dim=-1))
            else:
                prev_conditioning = self.prev_conditioning_projection['label'](prev_input_box_features)
            modality_embed = self.modality_embedding.weight[1][None, None].expand(label.size(0), label.size(1), -1)
        return boxes, tgt, prev_conditioning, modality_embed


@DECODER_REGISTRY.register()
class DetectionDiffusionDecoder(InstanceDiffusionDecoder):
    def __init__(self, cfg, input_shape):
        if cfg.MODEL.MASK_ON:
            raise ValueError("DetectionDiffusionDecoder cannot be used with MODEL.MASK_ON set to True.")
        super().__init__(cfg, input_shape)

    def _self_condition_from(self, outputs):
        pred_boxes, pred_labels, pred_masks = outputs
        return [pred_boxes[-1].detach(), pred_labels[-1].sigmoid().detach()]

    def denoise(self, noisy_input, ts_embed, self_condition, encoder_outputs, mode, attn_mask=None):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten, mask_flatten, spatial_shapes, level_start_index, valid_ratios, src_unflatten, output_memory, output_proposals = processed_encoder_features

        boxes, tgt, prev_conditioning, modality_embed = self._encode_noisy_input(mode, noisy_input, output_memory, output_proposals)
        condition_features = [prev_conditioning, modality_embed]

        # Self conditioning
        if self_condition is not None:
            self_condition_boxes, self_condition_labels = self_condition
            if self.use_image_features:
                self_condition_image_features = self.get_features_for_box(output_memory, output_proposals, self_condition_boxes)
            mask = 1.0
        else:
            self_condition_labels = torch.zeros(boxes.size(0), boxes.size(1), self.num_classes, device=boxes.device)
            self_condition_boxes = torch.zeros(boxes.size(0), boxes.size(1), 4, device=boxes.device)
            if self.use_image_features:
                self_condition_image_features = torch.zeros_like(tgt)
            mask = 0.0
        self_condition_box_features = self._blend_self_condition(self.self_condition_input_encoder['box'](self_condition_boxes), mask, tgt)
        self_condition_label_features = self._blend_self_condition(self.self_condition_input_encoder['label'](self_condition_labels), mask, tgt)
        if self.use_image_features:
            self_condition_features = torch.cat([self_condition_box_features, self_condition_label_features, self_condition_image_features], -1)
        else:
            self_condition_features = torch.cat([self_condition_box_features, self_condition_label_features], -1)
        condition_features.append(self._blend_self_condition(self.self_conditioning_projection[mode](self_condition_features), mask, tgt))

        return self._decode(tgt, boxes, condition_features, ts_embed, encoder_outputs, mode, attn_mask)

    def box_train(self, encoder_outputs, targets):
        processed_encoder_features, mask_features = encoder_outputs

        # Get GT boxes for diffusion
        gt_labels, gt_boxes = utils.get_detection_diffusion_inputs(targets, self.num_queries, self.num_classes, processed_encoder_features[0].device)

        # Apply noise to GT boxes
        # Sample random timesteps for each batch element
        t = torch.rand((gt_boxes.shape[0],), device=gt_boxes.device)
        noisy_boxes = self.box_schedule.q_sample(gt_boxes, t)
        ts_embed = self.time_mlp(t)

        # self conditioning
        pred_boxes, pred_labels, pred_masks = self._denoise_with_self_conditioning(self.box_schedule, noisy_boxes, ts_embed, encoder_outputs, 'box')

        # Compute losses
        num_gts = self._count_gts(targets, 'labels', gt_boxes.device)

        losses = {}
        for pred_idx in range(len(pred_boxes)):
            loss_dict, matched_indices = self.criterion({'pred_boxes': pred_boxes[pred_idx], 'pred_logits': pred_labels[pred_idx], 'pred_masks': pred_masks[pred_idx]}, targets, num_gts, return_indices=True)
            losses.update(self._finalize_losses(loss_dict, ('loss_mse_label', 'loss_mse_mask'), f'_box_{pred_idx}'))

        return losses, [pred_boxes[-1].detach().clone(), pred_labels[-1].detach().clone(), matched_indices, num_gts]

    def label_train(self, box_outputs, encoder_outputs, targets):
        prev_input_boxes, _, input_matched_indices, num_gts = box_outputs

        input_boxes, gt_labels, gt_boxes = self._replace_input_boxes(targets, prev_input_boxes, input_matched_indices)

        # Get DN boxes
        dn_boxes, gt_dn_boxes, gt_dn_labels, attn_mask, dn_matched_indices = self.get_dn_inputs(targets, self.num_queries)

        input_boxes, noisy_labels, ts_embed = self._noisy_label_inputs(input_boxes, dn_boxes, gt_labels, gt_dn_labels, gt_boxes.device)

        # self conditioning
        pred_boxes, pred_labels, pred_masks = self._denoise_with_self_conditioning(self.label_schedule, [input_boxes, noisy_labels], ts_embed, encoder_outputs, 'label', attn_mask)

        # Compute losses
        losses, matched_indices = self._matched_and_dn_losses(
            {'pred_boxes': pred_boxes, 'pred_logits': pred_labels, 'pred_masks': pred_masks},
            targets, num_gts, dn_matched_indices, 'label', ('loss_mse_bbox', 'loss_mse_mask'))
        return losses, [pred_boxes[-1].detach(), pred_labels[-1].detach(), matched_indices, num_gts]

    def run_train(self, processed_encoder_features, targets):
        # Run box diffusion
        box_losses, box_outputs = self.box_train(processed_encoder_features, targets)

        # Run label diffusion
        label_losses, label_outputs = self.label_train(box_outputs, processed_encoder_features, targets)

        # Combine losses
        losses = {}
        losses.update(box_losses)
        losses.update(label_losses)
        return losses

    def run_inference(self, encoder_outputs):
        # A stage whose schedule has 0 sample steps is skipped, the last stage that ran gives the outputs
        # Run box inference
        pred_boxes, pred_labels = self.run_box_inference(encoder_outputs)
        box_stage_labels = pred_labels

        # Apply NMS
        keep = None
        if self.box_schedule.sample_steps > 1:
            pred_boxes, _, keep = self.box_renewal(pred_boxes, pred_labels)
        else:
            pred_boxes = pred_boxes[-1]

        if self.label_schedule.sample_steps == 0:
            return pred_boxes, self._kept_logits(box_stage_labels, keep)

        # # Run label inference
        random_permutation = torch.randperm(pred_boxes.size(1))
        pred_boxes = pred_boxes[:, random_permutation]
        pred_boxes, pred_labels = self.run_label_inference(pred_boxes, encoder_outputs)

        # return torch.cat(pred_boxes, dim=1), torch.cat(pred_labels, dim=1)
        return pred_boxes[-1], pred_labels[-1]
        # return pred_boxes, utils.inverse_sigmoid(pred_labels)

    def box_renewal(self, pred_boxes, pred_labels):
        pred_boxes = torch.cat(pred_boxes, dim=1)[0]
        pred_labels = torch.cat(pred_labels, dim=1).sigmoid()[0]
        # filter_mask = pred_labels > 0
        # filter_inds = filter_mask.nonzero()

        # # 1. Select boxes and scores that pass the threshold
        # pred_boxes = pred_boxes[filter_inds[:, 0]]
        # scores = pred_labels[filter_mask]
        # labels = filter_inds[:, 1]
        scores, labels = pred_labels.max(dim=-1)

        # # 2. Apply NMS for each class independently.
        keep = batched_nms(box_cxcywh_to_xyxy(pred_boxes), scores, labels, self.test_nms_thresh)
        keep = keep[:self.num_queries]
        pred_boxes = pred_boxes[keep].unsqueeze(0)
        pred_labels = pred_labels[keep].unsqueeze(0)

        return pred_boxes, pred_labels, keep

    def run_box_inference(self, encoder_outputs):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten = processed_encoder_features[0]
        device = src_flatten.device

        # Initialize boxes and labels
        batch_size = src_flatten.shape[0]
        inputs = self.box_schedule.unscale_output(self.box_schedule.get_noise((batch_size, self.num_queries, 4), device=device))
        self_condition = None

        all_boxes, all_labels = [], []
        for (t_step, t_step_next) in self._timesteps(self.box_schedule, device):
            t = torch.full((batch_size,), t_step, device=device)
            t_next = torch.full((batch_size,), t_step_next, device=device)

            ts_embed = self.time_mlp(t)
            pred_boxes, pred_labels, _ = self.denoise(inputs, ts_embed, self_condition, encoder_outputs, mode='box')

            pred_boxes = pred_boxes[-1]
            pred_labels = pred_labels[-1]

            # DDIM Update
            if t_step_next > 0:
                inputs = self.box_schedule.p_sample(inputs, pred_boxes, t, t_next)

            all_boxes.append(pred_boxes)
            all_labels.append(pred_labels)
            self_condition = [pred_boxes.detach(), pred_labels.sigmoid().detach()]

            # Box renewal
            scores, labels = pred_labels[0].sigmoid().max(dim=-1)
            keep_idx = scores > 0.5
            random_inputs = self.box_schedule.unscale_output(self.box_schedule.get_noise((batch_size, self.num_queries, 4), device=device))
            inputs = torch.cat([inputs[0][keep_idx], random_inputs[0][~keep_idx]], dim=0).unsqueeze(0)

        return all_boxes, all_labels

    def run_label_inference(self, input_boxes, encoder_outputs):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten = processed_encoder_features[0]
        device = src_flatten.device

        # Initialize boxes and labels
        batch_size = input_boxes.shape[0]
        inputs = self.label_schedule.unscale_output(self.label_schedule.get_noise((batch_size, input_boxes.size(1), self.num_classes), device=device))
        self_condition = None

        all_boxes, all_labels = [], []
        for (t_step, t_step_next) in self._timesteps(self.label_schedule, device):
            t = torch.full((batch_size,), t_step, device=device)
            t_next = torch.full((batch_size,), t_step_next, device=device)

            ts_embed = self.time_mlp(t)
            pred_boxes, pred_labels, _ = self.denoise([input_boxes, inputs], ts_embed, self_condition, encoder_outputs, mode='label')

            pred_boxes = pred_boxes[-1]
            pred_labels = pred_labels[-1]

            # DDIM Update
            if t_step_next > 0:
                inputs = self.label_schedule.p_sample(inputs, pred_labels.sigmoid(), t, t_next)

            all_boxes.append(pred_boxes)
            all_labels.append(pred_labels)
            self_condition = [pred_boxes.detach(), pred_labels.sigmoid().detach()]
            input_boxes = pred_boxes.detach()

        return all_boxes, all_labels


@DECODER_REGISTRY.register()
class SegmentationDiffusionDecoder(InstanceDiffusionDecoder):
    def __init__(self, cfg, input_shape):
        if not cfg.MODEL.MASK_ON:
            raise ValueError("SegmentationDiffusionDecoder needs MODEL.MASK_ON to be True.")
        super().__init__(cfg, input_shape)

    def _define_learnable_layers(self, cfg):
        super()._define_learnable_layers(cfg)
        self.noisy_input_encoder['mask'] = utils.ROIlMaskEncoder(cfg, self.input_shape)
        self.self_condition_input_encoder['mask'] = utils.ROIlMaskEncoder(cfg, self.input_shape)
        self.prev_input_encoder['label'] = utils.MLP(self.num_classes, self.hidden_dim, self.hidden_dim, 3)
        self.input_timestep_conditioner['mask'] = self._timestep_projection()
        self.time_conditioner['mask'] = self._time_conditioner()
        self.input_tgt_encoder['mask'] = self._tgt_encoder()
        self.self_conditioning_projection['mask'] = self._mlp(self.hidden_dim * (3 + int(self.use_image_features)))
        self.prev_conditioning_projection['mask'] = self._mlp(self.hidden_dim * (3 if self.use_image_features else 2))

    def _self_condition_from(self, outputs):
        pred_boxes, pred_labels, pred_masks = outputs
        return [pred_boxes[-1].detach(), pred_labels[-1].sigmoid().detach(), pred_masks[-1].sigmoid().detach()]

    def denoise(self, noisy_input, ts_embed, self_condition, encoder_outputs, mode, attn_mask=None):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten, mask_flatten, spatial_shapes, level_start_index, valid_ratios, src_unflatten, output_memory, output_proposals = processed_encoder_features

        if mode == 'mask':
            boxes, label, noisy_masks = noisy_input
            tgt = self.noisy_input_encoder['mask'](noisy_masks, boxes)
            prev_input_box_features = self.prev_input_encoder['box'](boxes)
            prev_input_label_features = self.prev_input_encoder['label'](label)
            if self.use_image_features:
                prev_input_image_features = self.get_features_for_box(output_memory, output_proposals, boxes)
                prev_conditioning = self.prev_conditioning_projection['mask'](torch.cat([prev_input_box_features, prev_input_label_features, prev_input_image_features], dim=-1))
            else:
                prev_conditioning = self.prev_conditioning_projection['mask'](torch.cat([prev_input_box_features, prev_input_label_features], dim=-1))
            modality_embed = self.modality_embedding.weight[2][None, None].expand(noisy_masks.size(0), noisy_masks.size(1), -1)
        else:
            boxes, tgt, prev_conditioning, modality_embed = self._encode_noisy_input(mode, noisy_input, output_memory, output_proposals)
        condition_features = [prev_conditioning, modality_embed]

        # Self conditioning
        if self_condition is not None:
            self_condition_boxes, self_condition_labels, self_condition_masks = self_condition
            if self.use_image_features:
                self_condition_image_features = self.get_features_for_box(output_memory, output_proposals, self_condition_boxes)
            mask = 1.0
        else:
            self_condition_labels = torch.zeros(boxes.size(0), boxes.size(1), self.num_classes, device=boxes.device)
            self_condition_boxes = torch.zeros(boxes.size(0), boxes.size(1), 4, device=boxes.device)
            self_condition_masks = torch.zeros(boxes.size(0), boxes.size(1), self.mask_target_size, self.mask_target_size, device=boxes.device)
            if self.use_image_features:
                self_condition_image_features = torch.zeros_like(tgt)
            mask = 0.0
        self_condition_box_features = self._blend_self_condition(self.self_condition_input_encoder['box'](self_condition_boxes), mask, tgt)
        self_condition_label_features = self._blend_self_condition(self.self_condition_input_encoder['label'](self_condition_labels), mask, tgt)
        self_condition_mask_features = self._blend_self_condition(self.self_condition_input_encoder['mask'](self_condition_masks, self_condition_boxes), mask, tgt)
        if self.use_image_features:
            self_condition_features = torch.cat([self_condition_box_features, self_condition_label_features, self_condition_mask_features, self_condition_image_features], -1)
        else:
            self_condition_features = torch.cat([self_condition_box_features, self_condition_label_features, self_condition_mask_features], -1)
        condition_features.append(self._blend_self_condition(self.self_conditioning_projection[mode](self_condition_features), mask, tgt))

        return self._decode(tgt, boxes, condition_features, ts_embed, encoder_outputs, mode, attn_mask)

    def box_train(self, encoder_outputs, targets):
        processed_encoder_features, mask_features = encoder_outputs

        # Get GT boxes for diffusion
        gt_labels, gt_boxes = utils.get_detection_diffusion_inputs(targets, self.num_queries, self.num_classes, processed_encoder_features[0].device)

        # Apply noise to GT boxes
        # Sample random timesteps for each batch element
        t = torch.rand((gt_boxes.shape[0],), device=gt_boxes.device)
        noisy_boxes = self.box_schedule.q_sample(gt_boxes, t)
        ts_embed = self.time_mlp(t)

        # self conditioning
        pred_boxes, pred_labels, pred_masks = self._denoise_with_self_conditioning(self.box_schedule, noisy_boxes, ts_embed, encoder_outputs, 'box')

        # Compute losses
        num_gts = self._count_gts(targets, 'labels', gt_boxes.device)

        losses = {}
        for pred_idx in range(len(pred_boxes)):
            loss_dict, matched_indices = self.criterion({'pred_boxes': pred_boxes[pred_idx], 'pred_logits': pred_labels[pred_idx], 'pred_masks': pred_masks[pred_idx]}, targets, num_gts, return_indices=True)
            losses.update(self._finalize_losses(loss_dict, ('loss_mse_label', 'loss_mse_mask'), f'_box_{pred_idx}'))
        return losses, [pred_boxes[-1].detach().clone(), pred_labels[-1].detach().clone(), pred_masks[-1].detach().clone(), matched_indices, num_gts]

    def label_train(self, box_outputs, encoder_outputs, targets):
        processed_encoder_features, mask_features = encoder_outputs
        prev_input_boxes, _, _, input_matched_indices, num_gts = box_outputs

        input_boxes, gt_labels, gt_boxes = self._replace_input_boxes(targets, prev_input_boxes, input_matched_indices)

        # Get DN boxes
        dn_boxes, gt_dn_boxes, gt_dn_labels, gt_dn_masks, attn_mask, dn_matched_indices = self.get_dn_inputs(targets, self.num_queries, return_masks=True, mask_shape=mask_features.shape[2:])

        input_boxes, noisy_labels, ts_embed = self._noisy_label_inputs(input_boxes, dn_boxes, gt_labels, gt_dn_labels, gt_boxes.device)

        # self conditioning
        pred_boxes, pred_labels, pred_masks = self._denoise_with_self_conditioning(self.label_schedule, [input_boxes, noisy_labels], ts_embed, encoder_outputs, 'label', attn_mask)

        # Compute losses
        losses, matched_indices = self._matched_and_dn_losses(
            {'pred_boxes': pred_boxes, 'pred_logits': pred_labels, 'pred_masks': pred_masks},
            targets, num_gts, dn_matched_indices, 'label', ('loss_mse_bbox', 'loss_mse_mask'))

        return losses, [pred_boxes[-1].detach().clone(), pred_labels[-1].detach().clone(), pred_masks[-1].detach().clone(), matched_indices, num_gts, [dn_boxes, gt_dn_boxes, gt_dn_labels, gt_dn_masks, attn_mask, dn_matched_indices]]

    def mask_train(self, label_outputs, encoder_outputs, targets):
        processed_encoder_features, mask_features = encoder_outputs
        prev_input_boxes, prev_input_labels, _, input_matched_indices, num_gts, dn_inputs = label_outputs

        prev_input_labels = prev_input_labels.sigmoid()
        prev_input_matched_boxes = prev_input_boxes[:, :self.num_queries]
        prev_input_matched_labels = prev_input_labels[:, :self.num_queries]

        input_matched_boxes = prev_input_matched_boxes.clone()
        input_matched_labels = prev_input_matched_labels.clone()

        dn_input_boxes = prev_input_boxes[:, self.num_queries:]
        dn_input_labels = prev_input_labels[:, self.num_queries:]
        matched_indices = input_matched_indices

        # Get GT boxes for diffusion
        gt_labels, gt_boxes, gt_masks = utils.replace_input_with_gt_boxes(targets, input_matched_boxes, matched_indices, self.num_classes, return_masks=True, mask_shape=mask_features.shape[2:])

        # Get DN boxes
        _, gt_dn_boxes, gt_dn_labels, gt_dn_masks, attn_mask, dn_matched_indices = dn_inputs

        # Combine inputs
        input_boxes = torch.cat([input_matched_boxes, dn_input_boxes], dim=1)
        input_labels = torch.cat([input_matched_labels, dn_input_labels], dim=1)
        gt_boxes = torch.cat([gt_boxes, gt_dn_boxes], dim=1)

        # Apply noise to GT labels
        # Sample random timesteps for each batch element
        t = torch.rand((gt_masks.shape[0],), device=gt_boxes.device)
        noisy_masks = self.mask_schedule.q_sample(gt_masks, t)
        dn_noisy_masks = self.mask_schedule.q_sample(gt_dn_masks, t)
        noisy_masks = torch.cat([noisy_masks, dn_noisy_masks], dim=1)
        ts_embed = self.time_mlp(t)

        # self conditioning
        pred_boxes, pred_labels, pred_masks = self._denoise_with_self_conditioning(self.mask_schedule, [input_boxes, input_labels, noisy_masks], ts_embed, encoder_outputs, 'mask', attn_mask)

        losses, matched_indices = self._matched_and_dn_losses(
            {'pred_boxes': pred_boxes, 'pred_logits': pred_labels, 'pred_masks': pred_masks},
            targets, num_gts, dn_matched_indices, 'mask', ('loss_mse_bbox', 'loss_mse_label'))

        return losses, [pred_boxes[-1][:, :self.num_queries].detach(), pred_labels[-1][:, :self.num_queries].detach(), pred_masks[-1][:, :self.num_queries].detach(), matched_indices, num_gts]

    def box_renewal(self, pred_boxes, pred_labels, pred_masks):
        pred_boxes = torch.cat(pred_boxes, dim=1)[0]
        pred_labels = torch.cat(pred_labels, dim=1).sigmoid()[0]
        pred_masks = torch.cat(pred_masks, dim=1).sigmoid()[0]
        scores, labels = pred_labels.max(dim=-1)

        # # 2. Apply NMS for each class independently.
        keep = batched_nms(box_cxcywh_to_xyxy(pred_boxes), scores, labels, self.test_nms_thresh)
        keep = keep[:self.num_queries]
        pred_boxes = pred_boxes[keep].unsqueeze(0)
        pred_labels = pred_labels[keep].unsqueeze(0)
        pred_masks = pred_masks[keep].unsqueeze(0)

        return pred_boxes, pred_labels, pred_masks, keep

    def run_train(self, processed_encoder_features, targets):
        # Run box diffusion
        box_losses, box_outputs = self.box_train(processed_encoder_features, targets)

        # Run label diffusion
        label_losses, label_outputs = self.label_train(box_outputs, processed_encoder_features, targets)

        # Run mask diffusion
        mask_losses, mask_outputs = self.mask_train(label_outputs, processed_encoder_features, targets)

        # Combine losses
        losses = {}
        losses.update(box_losses)
        losses.update(label_losses)
        losses.update(mask_losses)
        return losses

    def run_inference(self, encoder_outputs):
        # A stage whose schedule has 0 sample steps is skipped, the last stage that ran gives the outputs
        # Run box inference
        pred_boxes, pred_labels, pred_masks = self.run_box_inference(encoder_outputs)
        box_stage_labels, box_stage_masks = pred_labels, pred_masks

        # Apply NMS
        keep = None
        if self.box_schedule.sample_steps > 1:
            pred_boxes, _, _, keep = self.box_renewal(pred_boxes, pred_labels, pred_masks)
        else:
            pred_boxes = pred_boxes[-1]

        if self.label_schedule.sample_steps > 0:
            # Run label inference
            random_permutation = torch.randperm(pred_boxes.size(1))
            pred_boxes = pred_boxes[:, random_permutation]
            pred_boxes, pred_labels, pred_masks = self.run_label_inference(pred_boxes, encoder_outputs)
            pred_boxes, pred_labels, pred_masks = pred_boxes[-1], pred_labels[-1], pred_masks[-1]
        else:
            pred_labels = self._kept_logits(box_stage_labels, keep)
            pred_masks = self._kept_logits(box_stage_masks, keep)

        if self.mask_schedule.sample_steps > 0:
            # # Run mask inference
            pred_labels = pred_labels.sigmoid()

            random_permutation = torch.randperm(pred_boxes.size(1))
            pred_boxes = pred_boxes[:, random_permutation]
            pred_labels = pred_labels[:, random_permutation]
            pred_boxes, pred_labels, pred_masks = self.run_mask_inference(pred_boxes, pred_labels, encoder_outputs)
            pred_boxes, pred_labels, pred_masks = pred_boxes[-1], pred_labels[-1], pred_masks[-1]
        return pred_boxes, pred_labels, pred_masks
        # return pred_boxes, utils.inverse_sigmoid(pred_labels), utils.inverse_sigmoid(pred_masks)

    def run_box_inference(self, encoder_outputs):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten = processed_encoder_features[0]
        device = src_flatten.device

        # Initialize boxes and labels
        batch_size = src_flatten.shape[0]
        inputs = self.box_schedule.unscale_output(self.box_schedule.get_noise((batch_size, self.num_queries, 4), device=device))
        self_condition = None

        all_boxes, all_labels, all_masks = [], [], []
        for (t_step, t_step_next) in self._timesteps(self.box_schedule, device):
            t = torch.full((batch_size,), t_step, device=device)
            t_next = torch.full((batch_size,), t_step_next, device=device)

            ts_embed = self.time_mlp(t)
            pred_boxes, pred_labels, pred_masks = self.denoise(inputs, ts_embed, self_condition, encoder_outputs, mode='box')

            pred_boxes = pred_boxes[-1]
            pred_labels = pred_labels[-1]
            pred_masks = pred_masks[-1]

            # DDIM Update
            if t_step_next > 0:
                inputs = self.box_schedule.p_sample(inputs, pred_boxes, t, t_next)

            # Box renewal
            scores, labels = pred_labels[0].sigmoid().max(dim=-1)
            keep_idx = scores > 0.5
            random_inputs = self.box_schedule.unscale_output(self.box_schedule.get_noise((batch_size, self.num_queries, 4), device=device))
            inputs = torch.cat([inputs[0][keep_idx], random_inputs[0][~keep_idx]], dim=0).unsqueeze(0)

            all_boxes.append(pred_boxes)
            all_labels.append(pred_labels)
            all_masks.append(pred_masks)
            self_condition = [pred_boxes.detach(), pred_labels.sigmoid().detach(), pred_masks.sigmoid().detach()]

        return all_boxes, all_labels, all_masks

    def run_label_inference(self, input_boxes, encoder_outputs):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten = processed_encoder_features[0]
        device = src_flatten.device

        # Initialize boxes and labels
        batch_size = input_boxes.shape[0]
        inputs = self.label_schedule.unscale_output(self.label_schedule.get_noise((batch_size, input_boxes.size(1), self.num_classes), device=device))
        self_condition = None

        all_boxes, all_labels, all_masks = [], [], []
        for (t_step, t_step_next) in self._timesteps(self.label_schedule, device):
            t = torch.full((batch_size,), t_step, device=device)
            t_next = torch.full((batch_size,), t_step_next, device=device)

            ts_embed = self.time_mlp(t)
            pred_boxes, pred_labels, pred_masks = self.denoise([input_boxes, inputs], ts_embed, self_condition, encoder_outputs, mode='label')

            pred_boxes = pred_boxes[-1]
            pred_labels = pred_labels[-1]
            pred_masks = pred_masks[-1]

            # DDIM Update
            if t_step_next > 0:
                inputs = self.label_schedule.p_sample(inputs, pred_labels.sigmoid(), t, t_next)

            all_boxes.append(pred_boxes)
            all_labels.append(pred_labels)
            all_masks.append(pred_masks)
            self_condition = [pred_boxes.clone().detach(), pred_labels.sigmoid().clone().detach(), pred_masks.sigmoid().clone().detach()]
            input_boxes = pred_boxes.clone().detach()

        return all_boxes, all_labels, all_masks

    def run_mask_inference(self, input_boxes, input_labels, encoder_outputs):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten = processed_encoder_features[0]
        device = src_flatten.device

        # Initialize boxes and labels
        batch_size = input_boxes.shape[0]
        inputs = self.mask_schedule.unscale_output(self.mask_schedule.get_noise((batch_size, input_boxes.size(1), mask_features.size(-2), mask_features.size(-1)), device=device))

        self_condition = None
        all_boxes, all_labels, all_masks = [], [], []
        for (t_step, t_step_next) in self._timesteps(self.mask_schedule, device):
            t = torch.full((batch_size,), t_step, device=device)
            t_next = torch.full((batch_size,), t_step_next, device=device)

            ts_embed = self.time_mlp(t)
            pred_boxes, pred_labels, pred_masks = self.denoise([input_boxes, input_labels, inputs], ts_embed, self_condition, encoder_outputs, mode='mask')

            pred_boxes = pred_boxes[-1]
            pred_labels = pred_labels[-1]
            pred_masks = pred_masks[-1]

            # DDIM Update
            if t_step_next > 0:
                inputs = self.mask_schedule.p_sample(inputs, pred_masks.sigmoid(), t, t_next)

            all_boxes.append(pred_boxes)
            all_labels.append(pred_labels)
            all_masks.append(pred_masks)
            self_condition = [pred_boxes.detach(), pred_labels.sigmoid().detach(), pred_masks.sigmoid().detach()]
            input_boxes = pred_boxes.detach()
            input_labels = pred_labels.sigmoid().detach()

        return all_boxes, all_labels, all_masks


@DECODER_REGISTRY.register()
class SceneGraphDiffusionDecoder(DiffusionDecoderBase):
    def __init__(self, cfg, input_shape):
        if cfg.MODEL.DECODER.USE_IMAGE_FEATURES:
            raise NotImplementedError("Image features are not supported by SceneGraphDiffusionDecoder yet.")
        super().__init__(cfg, input_shape)

    def _zero_parameters(self):
        super()._zero_parameters()
        nn.init.normal_(self.relation_embed.weight.data, std=0.01)
        nn.init.constant_(self.relation_embed.bias.data, 0)

    def _define_learnable_layers(self, cfg):
        query_dim = 4

        # Encoder Layers
        self._define_encoder_layers()

        # Decoder Layers
        self.subject_decoder_norm = nn.LayerNorm(self.hidden_dim)
        self.object_decoder_norm = nn.LayerNorm(self.hidden_dim)
        self.predicate_decoder_norm = nn.LayerNorm(self.hidden_dim)
        layer = build_decoder_layer(cfg)
        self.subject_layers = utils.get_clones(layer, self.num_layers)
        self.object_layers = utils.get_clones(layer, self.num_layers)
        self.predicate_layers = utils.get_clones(layer, self.num_layers)
        self.ref_point_head = utils.MLP(query_dim // 2 * self.hidden_dim, self.hidden_dim, self.hidden_dim, 2)

        # Prediction Layers
        self.bbox_embed = utils.MLP(self.hidden_dim, self.hidden_dim, 4, 3)
        self.class_embed = nn.Linear(self.hidden_dim, self.num_classes)
        self.relation_embed = nn.Linear(self.hidden_dim, self.num_relation_classes)
        self.mask_embed = utils.MLP(self.hidden_dim, self.hidden_dim, self.in_channels, 3)

        # Diffusion Layers
        self._define_time_embedding()
        self.noisy_input_encoder = nn.ModuleDict({
            'box': utils.FourierBoxEncoder(out_dim=self.hidden_dim),
            'label': utils.MLP(self.num_classes, self.hidden_dim, self.hidden_dim, 3),
            'relation': utils.MLP(self.num_relation_classes, self.hidden_dim, self.hidden_dim, 3),
        })
        self.self_condition_input_encoder = nn.ModuleDict({
            'box': utils.FourierBoxEncoder(out_dim=self.hidden_dim),
            'label': utils.MLP(self.num_classes, self.hidden_dim, self.hidden_dim, 3),
        })
        self.self_condition_relation_input_encoder = utils.MLP(self.num_relation_classes, self.hidden_dim, self.hidden_dim, 3)
        self.prev_input_encoder = nn.ModuleDict({
            'box': utils.FourierBoxEncoder(out_dim=self.hidden_dim),
        })
        stage_keys = [f'{role}_{stage}' for stage in ('box', 'label') for role in ROLES]
        self.input_timestep_conditioner = nn.ModuleDict({key: self._timestep_projection() for key in stage_keys})
        self.time_conditioner = nn.ModuleDict({key: self._time_conditioner() for key in stage_keys})
        self.input_tgt_encoder = nn.ModuleDict({key: self._tgt_encoder() for key in stage_keys})

        self.self_conditioning_projection = nn.ModuleDict({key: self._mlp(self.hidden_dim * 2) for key in stage_keys})
        self.prev_conditioning_projection = nn.ModuleDict({f'{role}_label': self._mlp(self.hidden_dim) for role in ROLES})
        self.input_norm = nn.LayerNorm(self.hidden_dim)
        self.object_combiner = nn.ModuleList([utils.MLP(self.hidden_dim, self.hidden_dim, self.hidden_dim * 2, 3) for _ in range(self.num_layers)])
        self.relation_combiner = nn.ModuleList([utils.MLP(self.hidden_dim * 2, self.hidden_dim * 2, self.hidden_dim * 2, 3) for _ in range(self.num_layers)])

    @torch.no_grad()
    def get_dn_inputs(self, targets, num_queries):
        indexer_nums = torch.arange(self.dn_num).to(targets[0]['boxes_xywh'].device)
        all_subject_jitter_boxes, all_subject_gt_boxes, all_subject_gt_labels, all_object_jitter_boxes, all_object_gt_boxes, all_object_gt_labels, all_relation_gt_labels, all_attn_mask, all_gt_idxs = [], [], [], [], [], [], [], [], []
        for target in targets:
            relations = target['relations']

            gt_boxes = target['boxes_xywh']
            gt_labels = target['labels']
            reset_gt_idxs = False

            if (gt_boxes.shape[0] == 0):
                # add dummy box and label
                gt_boxes = torch.zeros((1, 4), device=gt_boxes.device)
                gt_labels = torch.zeros((1,), device=gt_labels.device).long() + self.num_classes
                reset_gt_idxs = True

            if (relations.shape[0] == 0):
                # add dummy box and label
                relations = torch.zeros((1, 3), device=gt_labels.device).long()
                relations[0, 2] = self.num_relation_classes
                reset_gt_idxs = True

            indexer = indexer_nums % relations.shape[0]
            gt_idxs = indexer_nums, indexer

            if reset_gt_idxs:
                gt_idxs = torch.as_tensor([], dtype=torch.int64).to(gt_labels.device), torch.as_tensor([], dtype=torch.int64).to(gt_labels.device)

            gt_subject_boxes = gt_boxes[relations[:, 0]]
            gt_object_boxes = gt_boxes[relations[:, 1]]
            gt_subject_labels = gt_labels[relations[:, 0]]
            gt_object_labels = gt_labels[relations[:, 1]]
            gt_relation_labels = relations[:, 2]

            gt_subject_boxes_repeat = gt_subject_boxes[indexer]
            gt_subject_label_repeat = gt_subject_labels[indexer]
            gt_object_boxes_repeat = gt_object_boxes[indexer]
            gt_object_label_repeat = gt_object_labels[indexer]
            gt_relation_label_repeat = gt_relation_labels[indexer]

            # Create positive examples
            # Jitter boxes such that IoU is high
            jitter_subject_boxes_xywh = self._jitter_boxes(gt_subject_boxes_repeat)
            jitter_object_boxes_xywh = self._jitter_boxes(gt_object_boxes_repeat)

            # Create attention mask
            attn_mask = torch.zeros(num_queries + jitter_subject_boxes_xywh.shape[0], num_queries + jitter_subject_boxes_xywh.shape[0], device=jitter_subject_boxes_xywh.device, dtype=torch.bool)
            # Match query cannot see reconstruct
            attn_mask[:num_queries, num_queries:] = True
            # reconstruct cannot see each other

            blocks = indexer_nums // relations.shape[0]
            sub_attn_mask = (blocks.unsqueeze(-2) != blocks.unsqueeze(-1))
            attn_mask[num_queries:, num_queries:] = sub_attn_mask
            all_subject_jitter_boxes.append(jitter_subject_boxes_xywh)
            all_object_jitter_boxes.append(jitter_object_boxes_xywh)
            all_subject_gt_boxes.append(gt_subject_boxes_repeat)
            all_object_gt_boxes.append(gt_object_boxes_repeat)
            all_subject_gt_labels.append(gt_subject_label_repeat)
            all_object_gt_labels.append(gt_object_label_repeat)
            all_relation_gt_labels.append(gt_relation_label_repeat)
            all_attn_mask.append(attn_mask)
            all_gt_idxs.append(gt_idxs)

        return torch.stack(all_subject_jitter_boxes), torch.stack(all_subject_gt_boxes), torch.stack(all_subject_gt_labels), torch.stack(all_object_jitter_boxes), torch.stack(all_object_gt_boxes), torch.stack(all_object_gt_labels), torch.stack(all_relation_gt_labels), torch.repeat_interleave(torch.stack(all_attn_mask), self.num_heads, dim=0), all_gt_idxs

    def replace_boxes(self, targets, input_boxes, input_matched_indices):
        subject_output_boxes, object_output_boxes = [], []
        for idx, target in enumerate(targets):
            curr_matched_gt_idxs = input_matched_indices[idx]
            curr_relations = target['relations'][curr_matched_gt_idxs[1]]
            subject_input_boxes, object_input_boxes = input_boxes

            proposal_subject_boxes = subject_input_boxes[idx][curr_matched_gt_idxs[0]]
            proposal_object_boxes = object_input_boxes[idx][curr_matched_gt_idxs[0]]
            gt_subject_boxes = target['boxes_xyxy'][curr_relations[:, 0]]
            gt_object_boxes = target['boxes_xyxy'][curr_relations[:, 1]]

            subject_output_box = subject_input_boxes[idx].clone()
            object_output_box = object_input_boxes[idx].clone()

            self._replace_unmatched_boxes(proposal_subject_boxes, gt_subject_boxes)
            self._replace_unmatched_boxes(proposal_object_boxes, gt_object_boxes)

            subject_output_box[curr_matched_gt_idxs[0]] = proposal_subject_boxes.clone()
            object_output_box[curr_matched_gt_idxs[0]] = proposal_object_boxes.clone()
            subject_output_boxes.append(subject_output_box)
            object_output_boxes.append(object_output_box)

        return torch.stack(subject_output_boxes), torch.stack(object_output_boxes)

    def get_box_from_center_coords(self, center_coords1, center_coords2):
        x_min = torch.min(center_coords1[..., 0], center_coords2[..., 0])
        y_min = torch.min(center_coords1[..., 1], center_coords2[..., 1])
        x_max = torch.max(center_coords1[..., 0], center_coords2[..., 0])
        y_max = torch.max(center_coords1[..., 1], center_coords2[..., 1])

        boxes = torch.stack([x_min, y_min, x_max, y_max], dim=-1)
        return box_xyxy_to_cxcywh(boxes)

    def _self_condition_from(self, outputs):
        pred_subject_boxes, pred_subject_labels, pred_object_boxes, pred_object_labels, pred_relation_labels = outputs[:5]
        return [pred_subject_boxes[-1].detach(), pred_subject_labels[-1].sigmoid().detach(), pred_object_boxes[-1].detach(), pred_object_labels[-1].sigmoid().detach(), pred_relation_labels[-1].sigmoid().detach()]

    @staticmethod
    def _criterion_inputs(outputs):
        # outputs is the tuple returned by denoise: each entry is a list over decoder layers
        subject_boxes, subject_labels, object_boxes, object_labels, relation_labels, relation_boxes, subject_masks, object_masks, predicate_masks = outputs
        return {
            'pred_subject_boxes': subject_boxes,
            'pred_object_boxes': object_boxes,
            'pred_subject_logits': subject_labels,
            'pred_object_logits': object_labels,
            'pred_relation_logits': relation_labels,
            'pred_relation_boxes': relation_boxes,
            'pred_subject_masks': subject_masks,
            'pred_object_masks': object_masks,
            'pred_predicate_masks': predicate_masks,
        }

    def _run_layer(self, layer, tgt, query_pos, query_sine_embed, boxes_input, conditioning, encoder_inputs, attn_mask):
        src_flatten, mask_flatten, spatial_shapes, level_start_index = encoder_inputs
        return layer(
            tgt=tgt,
            tgt_query_pos=query_pos,
            tgt_query_sine_embed=query_sine_embed,
            tgt_key_padding_mask=None,
            tgt_reference_points=boxes_input,
            memory=src_flatten,
            memory_key_padding_mask=mask_flatten,
            memory_level_start_index=level_start_index,
            memory_spatial_shapes=spatial_shapes,
            memory_pos=None,
            self_attn_mask=attn_mask,
            cross_attn_mask=None,
            time_conditioning=conditioning,
        )

    def denoise(self, noisy_input, ts_embed, self_condition, encoder_outputs, mode, attn_mask=None):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten, mask_flatten, spatial_shapes, level_start_index, valid_ratios, src_unflatten, output_memory, output_proposals = processed_encoder_features

        if mode == 'box':
            subject_boxes, object_boxes = noisy_input
            predicate_boxes = self.get_box_from_center_coords(subject_boxes[..., :2], object_boxes[..., :2])
            tgts = [self.noisy_input_encoder['box'](boxes) for boxes in (subject_boxes, object_boxes, predicate_boxes)]
            prev_conditioning = [torch.zeros_like(tgt) for tgt in tgts]
            modality_embed = self.modality_embedding.weight[0][None, None].expand(subject_boxes.size(0), subject_boxes.size(1), -1)
        else:
            subject_boxes, subject_labels, object_boxes, object_labels, relation_labels = noisy_input
            predicate_boxes = self.get_box_from_center_coords(subject_boxes[..., :2], object_boxes[..., :2])
            tgts = [
                self.noisy_input_encoder['label'](subject_labels),
                self.noisy_input_encoder['label'](object_labels),
                self.noisy_input_encoder['relation'](relation_labels),
            ]

            prev_input_box_features = [self.prev_input_encoder['box'](boxes) for boxes in (subject_boxes, object_boxes, predicate_boxes)]
            prev_conditioning = [self.prev_conditioning_projection[f'{role}_label'](features) for role, features in zip(ROLES, prev_input_box_features)]
            modality_embed = self.modality_embedding.weight[1][None, None].expand(subject_labels.size(0), subject_labels.size(1), -1)

        # Self conditioning
        if self_condition is not None:
            self_condition_subject_boxes, self_condition_subject_labels, self_condition_object_boxes, self_condition_object_labels, self_condition_relation_labels = self_condition
            self_condition_predicate_boxes = self.get_box_from_center_coords(self_condition_subject_boxes[..., :2], self_condition_object_boxes[..., :2])
            mask = 1.0
        else:
            self_condition_subject_labels = torch.zeros(subject_boxes.size(0), subject_boxes.size(1), self.num_classes, device=subject_boxes.device)
            self_condition_object_labels = torch.zeros(object_boxes.size(0), object_boxes.size(1), self.num_classes, device=object_boxes.device)
            self_condition_relation_labels = torch.zeros(subject_boxes.size(0), subject_boxes.size(1), self.num_relation_classes, device=subject_boxes.device)
            self_condition_subject_boxes = torch.zeros(subject_boxes.size(0), subject_boxes.size(1), 4, device=subject_boxes.device)
            self_condition_object_boxes = torch.zeros(object_boxes.size(0), object_boxes.size(1), 4, device=object_boxes.device)
            self_condition_predicate_boxes = torch.zeros(subject_boxes.size(0), subject_boxes.size(1), 4, device=subject_boxes.device)
            mask = 0.0
        self_condition_box_features = [
            self._blend_self_condition(self.self_condition_input_encoder['box'](boxes), mask, tgt)
            for boxes, tgt in zip((self_condition_subject_boxes, self_condition_object_boxes, self_condition_predicate_boxes), tgts)
        ]
        self_condition_label_features = [
            self._blend_self_condition(self.self_condition_input_encoder['label'](self_condition_subject_labels), mask, tgts[0]),
            self._blend_self_condition(self.self_condition_input_encoder['label'](self_condition_object_labels), mask, tgts[1]),
            self._blend_self_condition(self.self_condition_relation_input_encoder(self_condition_relation_labels), mask, tgts[2]),
        ]
        self_condition_features = [torch.cat([box_features, label_features], dim=-1) for box_features, label_features in zip(self_condition_box_features, self_condition_label_features)]
        self_conditioning = [
            self._blend_self_condition(self.self_conditioning_projection[f'{role}_{mode}'](features), mask, tgt)
            for role, features, tgt in zip(ROLES, self_condition_features, tgts)
        ]

        # Timestep
        timestep_conditioning = [
            self.input_timestep_conditioner[f'{role}_{mode}'](ts_embed).unsqueeze(1).expand_as(tgt)
            for role, tgt in zip(ROLES, tgts)
        ]

        for i, role in enumerate(ROLES):
            condition_features = torch.cat([prev_conditioning[i], modality_embed, self_conditioning[i], timestep_conditioning[i]], -1)
            condition_features_scale, condition_features_shift = self.input_tgt_encoder[f'{role}_{mode}'](condition_features).chunk(2, dim=-1)
            tgts[i] = (tgts[i] * (1 + condition_features_scale)) + condition_features_shift
            tgts[i] = self.input_norm(tgts[i])
        subject_tgt, object_tgt, predicate_tgt = [tgt.transpose(0, 1) for tgt in tgts]  # bs, nq, d_model -> nq, bs, d_model
        subject_boxes = subject_boxes.transpose(0, 1)  # bs, nq, 4 -> nq, bs, 4
        object_boxes = object_boxes.transpose(0, 1)  # bs, nq, 4 -> nq, bs, 4
        predicate_boxes = predicate_boxes.transpose(0, 1)  # bs, nq, 4 -> nq, bs, 4
        src_flatten = src_flatten.transpose(0, 1)  # bs, hw, d_model -> hw, bs, d_model
        ts_embed = ts_embed.unsqueeze(0)
        encoder_inputs = (src_flatten, mask_flatten, spatial_shapes, level_start_index)

        predicted_subject_boxes, predicted_subject_labels, predicted_object_boxes, predicted_object_labels, predicted_relation_labels, predicted_relation_boxes = [], [], [], [], [], []
        predicted_subject_masks, predicted_object_masks, predicted_predicate_masks = [], [], []
        for layer_idx in range(self.num_layers):
            input_boxes = [boxes.detach() for boxes in (subject_boxes, object_boxes, predicate_boxes)]
            boxes_input = [boxes[:, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[None, :] for boxes in input_boxes]  # nq, bs, nlevel, 4
            query_sine_embed = [self.get_sine_embed_for_box(boxes, valid_ratios) for boxes in input_boxes]  # nq, bs, 256*2
            query_pos = [self.ref_point_head(embed) for embed in query_sine_embed]  # nq, bs, 256

            # Time conditioning
            conditioning = [self.time_conditioner[f'{role}_{mode}'][layer_idx](ts_embed) for role in ROLES]

            # Run decoder
            subject_tgt = self._run_layer(self.subject_layers[layer_idx], subject_tgt, query_pos[0], query_sine_embed[0], boxes_input[0], conditioning[0], encoder_inputs, attn_mask)

            subject_tgt_scale, subject_tgt_shift = self.object_combiner[layer_idx](subject_tgt).chunk(2, dim=-1)
            object_tgt = (object_tgt * (1 + subject_tgt_scale)) + subject_tgt_shift
            object_tgt = self._run_layer(self.object_layers[layer_idx], object_tgt, query_pos[1], query_sine_embed[1], boxes_input[1], conditioning[1], encoder_inputs, attn_mask)

            sub_obj_tgt_scale, sub_obj_tgt_shift = self.relation_combiner[layer_idx](torch.cat([subject_tgt, object_tgt], dim=-1)).chunk(2, dim=-1)
            predicate_tgt = (predicate_tgt * (1 + sub_obj_tgt_scale)) + sub_obj_tgt_shift
            predicate_tgt = self._run_layer(self.predicate_layers[layer_idx], predicate_tgt, query_pos[2], query_sine_embed[2], boxes_input[2], conditioning[2], encoder_inputs, attn_mask)

            subject_tgt = self.subject_decoder_norm(subject_tgt)
            object_tgt = self.object_decoder_norm(object_tgt)
            predicate_tgt = self.predicate_decoder_norm(predicate_tgt)

            predicted_subject_box = (self.bbox_embed(subject_tgt) + utils.inverse_sigmoid(subject_boxes)).sigmoid()
            predicted_object_box = (self.bbox_embed(object_tgt) + utils.inverse_sigmoid(object_boxes)).sigmoid()
            predicted_predicate_box = (self.bbox_embed(predicate_tgt) + utils.inverse_sigmoid(predicate_boxes)).sigmoid()
            predicted_subject_label = self.class_embed(subject_tgt)
            predicted_object_label = self.class_embed(object_tgt)
            predicted_relation_label = self.relation_embed(predicate_tgt)

            predicted_masks = []
            for tgt in (subject_tgt, object_tgt, predicate_tgt):
                mask_embed = self.mask_embed(tgt)
                mask_embed = mask_embed.transpose(0, 1)
                predicted_masks.append(torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features))
            predicted_subject_mask, predicted_object_mask, predicted_predicate_mask = predicted_masks

            subject_boxes = predicted_subject_box
            object_boxes = predicted_object_box
            predicate_boxes = self.get_box_from_center_coords(subject_boxes[..., :2], object_boxes[..., :2])
            predicted_subject_boxes.append(predicted_subject_box.transpose(0, 1))
            predicted_object_boxes.append(predicted_object_box.transpose(0, 1))
            predicted_subject_labels.append(predicted_subject_label.transpose(0, 1))
            predicted_object_labels.append(predicted_object_label.transpose(0, 1))
            predicted_relation_labels.append(predicted_relation_label.transpose(0, 1))
            predicted_relation_boxes.append(predicted_predicate_box.transpose(0, 1))
            predicted_subject_masks.append(predicted_subject_mask)
            predicted_object_masks.append(predicted_object_mask)
            predicted_predicate_masks.append(predicted_predicate_mask)

        return predicted_subject_boxes, predicted_subject_labels, predicted_object_boxes, predicted_object_labels, predicted_relation_labels, predicted_relation_boxes, predicted_subject_masks, predicted_object_masks, predicted_predicate_masks

    def box_train(self, encoder_outputs, targets):
        processed_encoder_features, mask_features = encoder_outputs

        # Get GT boxes for diffusion
        gt_subject_labels, gt_subject_boxes, gt_object_labels, gt_object_boxes, gt_relation_labels = utils.get_scenegraph_diffusion_inputs(targets, self.num_queries, self.num_classes, self.num_relation_classes, processed_encoder_features[0].device)

        # Apply noise to GT boxes
        # Sample random timesteps for each batch element
        t = torch.rand((gt_subject_boxes.shape[0],), device=gt_subject_boxes.device)
        noisy_subject_boxes = self.box_schedule.q_sample(gt_subject_boxes, t)
        noisy_object_boxes = self.box_schedule.q_sample(gt_object_boxes, t)
        ts_embed = self.time_mlp(t)

        # self conditioning
        outputs = self._denoise_with_self_conditioning(self.box_schedule, [noisy_subject_boxes, noisy_object_boxes], ts_embed, encoder_outputs, 'box')
        pred_subject_boxes, pred_subject_labels, pred_object_boxes, pred_object_labels, pred_relation_labels = outputs[:5]
        preds = self._criterion_inputs(outputs)

        # Compute losses
        num_gts = self._count_gts(targets, 'relations', gt_subject_boxes.device)
        losses = {}

        for pred_idx in range(len(pred_subject_boxes)):
            loss_dict, matched_indices = self.criterion({k: v[pred_idx] for k, v in preds.items()}, targets, num_gts, return_indices=True)
            losses.update(self._finalize_losses(loss_dict, ('loss_mse_label',), f'_box_{pred_idx}'))
        return losses, [pred_subject_boxes[-1].detach().clone(), pred_subject_labels[-1].detach().clone(), pred_object_boxes[-1].detach().clone(), pred_object_labels[-1].detach().clone(), pred_relation_labels[-1].detach().clone(), matched_indices, num_gts]

    def label_train(self, box_outputs, encoder_outputs, targets):
        prev_input_subject_boxes, _, prev_input_object_boxes, _, _, input_matched_indices, num_gts = box_outputs

        if not self.label_schedule.replace_input_box:
            raise ValueError("Currently only support replacing input boxes with jittered GT boxes for unmatched GT boxes. Set replace_input_box to True in config.")
        input_subject_boxes, input_object_boxes = self.replace_boxes(targets, [prev_input_subject_boxes.clone(), prev_input_object_boxes.clone()], input_matched_indices)
        matched_indices = input_matched_indices

        # Get GT boxes for diffusion
        gt_subject_labels, gt_subject_boxes, gt_object_labels, gt_object_boxes, gt_relation_labels = utils.replace_scenegraph_input_with_gt_mult_combined(targets, [input_subject_boxes, input_object_boxes], matched_indices, self.num_classes, self.num_relation_classes)

        # Get DN boxes
        dn_subject_boxes, gt_dn_subject_boxes, gt_dn_subject_labels, dn_object_boxes, gt_dn_object_boxes, gt_dn_object_labels, gt_dn_relation_labels, attn_mask, dn_matched_indices = self.get_dn_inputs(targets, self.num_queries)

        # Combine inputs
        input_subject_boxes = torch.cat([input_subject_boxes, dn_subject_boxes], dim=1)
        input_object_boxes = torch.cat([input_object_boxes, dn_object_boxes], dim=1)

        gt_subject_labels_onehot = F.one_hot(gt_subject_labels, num_classes=self.num_classes + 1)[..., :-1].float()
        gt_dn_subject_labels_onehot = F.one_hot(gt_dn_subject_labels, num_classes=self.num_classes + 1)[..., :-1].float()

        gt_object_labels_onehot = F.one_hot(gt_object_labels, num_classes=self.num_classes + 1)[..., :-1].float()
        gt_dn_object_labels_onehot = F.one_hot(gt_dn_object_labels, num_classes=self.num_classes + 1)[..., :-1].float()

        gt_relation_labels_onehot = F.one_hot(gt_relation_labels, num_classes=self.num_relation_classes + 1)[..., :-1].float()
        gt_dn_relation_labels_onehot = F.one_hot(gt_dn_relation_labels, num_classes=self.num_relation_classes + 1)[..., :-1].float()

        # Apply noise to GT labels
        # Sample random timesteps for each batch element
        t = torch.rand((gt_subject_labels.shape[0],), device=gt_subject_boxes.device)
        noisy_subject_labels = self.label_schedule.q_sample(gt_subject_labels_onehot, t)
        noisy_object_labels = self.label_schedule.q_sample(gt_object_labels_onehot, t)
        noisy_relation_labels = self.label_schedule.q_sample(gt_relation_labels_onehot, t)
        dn_noisy_subject_labels = self.label_schedule.q_sample(gt_dn_subject_labels_onehot, t)
        dn_noisy_object_labels = self.label_schedule.q_sample(gt_dn_object_labels_onehot, t)
        dn_noisy_relation_labels = self.label_schedule.q_sample(gt_dn_relation_labels_onehot, t)

        noisy_subject_labels = torch.cat([noisy_subject_labels, dn_noisy_subject_labels], dim=1)
        noisy_object_labels = torch.cat([noisy_object_labels, dn_noisy_object_labels], dim=1)
        noisy_relation_labels = torch.cat([noisy_relation_labels, dn_noisy_relation_labels], dim=1)
        ts_embed = self.time_mlp(t)

        # self conditioning
        outputs = self._denoise_with_self_conditioning(self.label_schedule, [input_subject_boxes, noisy_subject_labels, input_object_boxes, noisy_object_labels, noisy_relation_labels], ts_embed, encoder_outputs, 'label', attn_mask)
        pred_subject_boxes, pred_subject_labels, pred_object_boxes, pred_object_labels, pred_relation_labels = outputs[:5]

        # Compute losses
        losses, matched_indices = self._matched_and_dn_losses(self._criterion_inputs(outputs), targets, num_gts, dn_matched_indices, 'label', ('loss_mse_bbox',))
        return losses, [pred_subject_boxes[-1].detach().clone(), pred_subject_labels[-1].detach().clone(), pred_object_boxes[-1].detach().clone(), pred_object_labels[-1].detach().clone(), pred_relation_labels[-1].detach().clone(), matched_indices, num_gts]

    def run_train(self, processed_encoder_features, targets):
        # Run box diffusion
        box_losses, box_outputs = self.box_train(processed_encoder_features, targets)

        # Run label diffusion
        label_losses, label_outputs = self.label_train(box_outputs, processed_encoder_features, targets)

        # Combine losses
        losses = {}
        losses.update(box_losses)
        losses.update(label_losses)
        return losses

    def run_inference(self, encoder_outputs):
        # A stage whose schedule has 0 sample steps is skipped, the last stage that ran gives the outputs
        # Run box inference
        pred_subject_boxes, pred_subject_labels, pred_object_boxes, pred_object_labels, pred_relation_labels = self.run_box_inference(encoder_outputs)
        box_stage_labels = pred_subject_labels, pred_object_labels, pred_relation_labels

        # Apply NMS
        selected_queries = None
        if self.box_schedule.sample_steps > 1:
            pred_subject_boxes, _, pred_object_boxes, _, _, _, selected_queries = self.box_renewal({'relation_subject_boxes': pred_subject_boxes, 'relation_object_boxes': pred_object_boxes, 'relation_subject_logits': pred_subject_labels, 'relation_object_logits': pred_object_labels, 'relation_logits': pred_relation_labels})
        else:
            pred_subject_boxes = pred_subject_boxes[-1]
            pred_object_boxes = pred_object_boxes[-1]

        if self.label_schedule.sample_steps == 0:
            subject_labels, object_labels, relation_labels = (self._kept_logits(labels, selected_queries) for labels in box_stage_labels)
            return pred_subject_boxes, subject_labels, pred_object_boxes, object_labels, relation_labels

        # Run label inference
        random_permutation = torch.randperm(pred_subject_boxes.size(1))
        pred_subject_boxes = pred_subject_boxes[:, random_permutation]
        pred_object_boxes = pred_object_boxes[:, random_permutation]
        pred_subject_boxes, pred_subject_labels, pred_object_boxes, pred_object_labels, pred_relation_labels = self.run_label_inference(pred_subject_boxes, pred_object_boxes, encoder_outputs)

        return pred_subject_boxes[-1], pred_subject_labels[-1], pred_object_boxes[-1], pred_object_labels[-1], pred_relation_labels[-1]
        # return pred_subject_boxes, utils.inverse_sigmoid(pred_subject_labels), pred_object_boxes, utils.inverse_sigmoid(pred_object_labels), utils.inverse_sigmoid(pred_relation_labels)

    def run_box_inference(self, encoder_outputs):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten = processed_encoder_features[0]
        device = src_flatten.device

        # Initialize boxes and labels
        batch_size = src_flatten.shape[0]
        subject_inputs = self.box_schedule.unscale_output(self.box_schedule.get_noise((batch_size, self.num_queries, 4), device=device))
        object_inputs = self.box_schedule.unscale_output(self.box_schedule.get_noise((batch_size, self.num_queries, 4), device=device))
        self_condition = None

        all_subject_boxes, all_subject_labels, all_object_boxes, all_object_labels, all_relation_labels = [], [], [], [], []
        for (t_step, t_step_next) in self._timesteps(self.box_schedule, device):
            t = torch.full((batch_size,), t_step, device=device)
            t_next = torch.full((batch_size,), t_step_next, device=device)

            ts_embed = self.time_mlp(t)
            pred_subject_boxes, pred_subject_labels, pred_object_boxes, pred_object_labels, pred_relation_labels, _, _, _, _ = self.denoise([subject_inputs, object_inputs], ts_embed, self_condition, encoder_outputs, mode='box')

            pred_subject_boxes = pred_subject_boxes[-1]
            pred_object_boxes = pred_object_boxes[-1]
            pred_subject_labels = pred_subject_labels[-1]
            pred_object_labels = pred_object_labels[-1]
            pred_relation_labels = pred_relation_labels[-1]

            # DDIM Update
            if t_step_next > 0:
                subject_inputs = self.box_schedule.p_sample(subject_inputs, pred_subject_boxes, t, t_next)
                object_inputs = self.box_schedule.p_sample(object_inputs, pred_object_boxes, t, t_next)

            all_subject_boxes.append(pred_subject_boxes)
            all_subject_labels.append(pred_subject_labels)
            all_object_boxes.append(pred_object_boxes)
            all_object_labels.append(pred_object_labels)
            all_relation_labels.append(pred_relation_labels)

            self_condition = [pred_subject_boxes.detach(), pred_subject_labels.sigmoid().detach(), pred_object_boxes.detach(), pred_object_labels.sigmoid().detach(), pred_relation_labels.sigmoid().detach()]

            # Box renewal
            if t_step_next > 0:
                pred_subject_boxes, pred_subject_labels, pred_object_boxes, pred_object_labels, pred_relation_labels, keep_idx, _ = self.box_renewal({'relation_subject_boxes': [pred_subject_boxes], 'relation_object_boxes': [pred_object_boxes], 'relation_subject_logits': [pred_subject_labels], 'relation_object_logits': [pred_object_labels], 'relation_logits': [pred_relation_labels]})
                random_subject_inputs = self.box_schedule.unscale_output(self.box_schedule.get_noise((batch_size, self.num_queries, 4), device=device))
                random_object_inputs = self.box_schedule.unscale_output(self.box_schedule.get_noise((batch_size, self.num_queries, 4), device=device))
                num_to_add = self.num_queries - len(keep_idx)
                if num_to_add > 0:
                    subject_inputs = torch.cat([subject_inputs[0][keep_idx], random_subject_inputs[0][:num_to_add]], dim=0).unsqueeze(0)
                    object_inputs = torch.cat([object_inputs[0][keep_idx], random_object_inputs[0][:num_to_add]], dim=0).unsqueeze(0)

        return all_subject_boxes, all_subject_labels, all_object_boxes, all_object_labels, all_relation_labels

    def run_label_inference(self, input_subject_boxes, input_object_boxes, encoder_outputs):
        processed_encoder_features, mask_features = encoder_outputs
        src_flatten = processed_encoder_features[0]
        device = src_flatten.device

        # Initialize boxes and labels
        batch_size = input_subject_boxes.shape[0]
        subject_inputs = self.label_schedule.unscale_output(self.label_schedule.get_noise((batch_size, input_subject_boxes.size(1), self.num_classes), device=device))
        object_inputs = self.label_schedule.unscale_output(self.label_schedule.get_noise((batch_size, input_subject_boxes.size(1), self.num_classes), device=device))
        predicate_inputs = self.label_schedule.unscale_output(self.label_schedule.get_noise((batch_size, input_subject_boxes.size(1), self.num_relation_classes), device=device))
        self_condition = None

        all_subject_boxes, all_subject_labels, all_object_boxes, all_object_labels, all_relation_labels = [], [], [], [], []
        for (t_step, t_step_next) in self._timesteps(self.label_schedule, device):
            t = torch.full((batch_size,), t_step, device=device)
            t_next = torch.full((batch_size,), t_step_next, device=device)

            ts_embed = self.time_mlp(t)
            pred_subject_boxes, pred_subject_labels, pred_object_boxes, pred_object_labels, pred_relation_labels, _, _, _, _ = self.denoise([input_subject_boxes, subject_inputs, input_object_boxes, object_inputs, predicate_inputs], ts_embed, self_condition, encoder_outputs, mode='label')

            pred_subject_boxes = pred_subject_boxes[-1]
            pred_object_boxes = pred_object_boxes[-1]
            pred_subject_labels = pred_subject_labels[-1]
            pred_object_labels = pred_object_labels[-1]
            pred_relation_labels = pred_relation_labels[-1]

            # DDIM Update
            if t_step_next > 0:
                subject_inputs = self.label_schedule.p_sample(subject_inputs, pred_subject_labels.sigmoid(), t, t_next)
                object_inputs = self.label_schedule.p_sample(object_inputs, pred_object_labels.sigmoid(), t, t_next)
                predicate_inputs = self.label_schedule.p_sample(predicate_inputs, pred_relation_labels.sigmoid(), t, t_next)

            all_subject_boxes.append(pred_subject_boxes)
            all_subject_labels.append(pred_subject_labels)
            all_object_boxes.append(pred_object_boxes)
            all_object_labels.append(pred_object_labels)
            all_relation_labels.append(pred_relation_labels)

            self_condition = [pred_subject_boxes.detach(), pred_subject_labels.sigmoid().detach(), pred_object_boxes.detach(), pred_object_labels.sigmoid().detach(), pred_relation_labels.sigmoid().detach()]
            input_subject_boxes = pred_subject_boxes.detach()
            input_object_boxes = pred_object_boxes.detach()

        return all_subject_boxes, all_subject_labels, all_object_boxes, all_object_labels, all_relation_labels

    @staticmethod
    def _assign_to_kept_boxes(boxes, scores, classes, keep, nms_thresh):
        # Gives every box the position in keep of the kept box that NMS suppressed it with: the first kept box in NMS order of the same class
        # that has a score at least as high and an IoU above the threshold. Kept boxes are assigned to themselves.
        ious = pairwise_iou(boxes, boxes[keep])
        same_class = classes.unsqueeze(1) == classes[keep].unsqueeze(0)
        suppresses = same_class & (scores[keep].unsqueeze(0) >= scores.unsqueeze(1)) & (ious > nms_thresh)
        assignment = suppresses.int().argmax(dim=1)

        # A rounding difference in the IoU can leave a suppressed box without a match, use the closest kept box of its class
        closest = torch.where(same_class, ious, torch.full_like(ious, -1.0)).argmax(dim=1)
        assignment = torch.where(suppresses.any(dim=1), assignment, closest)
        assignment[keep] = torch.arange(len(keep), device=keep.device)
        return assignment

    def box_renewal(self, output):
        relation_subject_logits = torch.cat([x for x in output['relation_subject_logits']], dim=1)[0]
        relation_object_logits = torch.cat([x for x in output['relation_object_logits']], dim=1)[0]
        relation_subject_boxes = torch.cat([x for x in output['relation_subject_boxes']], dim=1)[0]
        relation_object_boxes = torch.cat([x for x in output['relation_object_boxes']], dim=1)[0]
        relation_logits = torch.cat([x for x in output['relation_logits']], dim=1)[0]

        relation_probs = relation_logits.sigmoid()
        subject_probs = relation_subject_logits.sigmoid()
        object_probs = relation_object_logits.sigmoid()

        # Every box keeps only its best class
        scores_per_image_s, labels_per_image_s = subject_probs.max(-1)
        scores_per_image_o, labels_per_image_o = object_probs.max(-1)
        scores_per_image_r, labels_per_image_r = relation_probs.max(-1)

        box_per_image_s = relation_subject_boxes
        box_per_image_o = relation_object_boxes

        image_boxes = torch.cat([box_per_image_s, box_per_image_o])
        image_boxes_xyxy = Boxes(box_cxcywh_to_xyxy(image_boxes))
        image_scores = torch.cat([scores_per_image_s, scores_per_image_o])
        image_pred_classes = torch.cat([labels_per_image_s, labels_per_image_o])
        keep = batched_nms(image_boxes_xyxy.tensor, image_scores, image_pred_classes, self.test_nms_thresh)
        iou_assignments = self._assign_to_kept_boxes(image_boxes_xyxy, image_scores, image_pred_classes, keep, self.test_nms_thresh)

        pred_boxes = image_boxes[keep]
        rel_pair_idx = torch.stack(torch.split(iou_assignments, labels_per_image_s.size(0)), 1)
        triple_scores = scores_per_image_r * scores_per_image_s * scores_per_image_o

        _, sorting_idx = torch.sort(triple_scores, descending=True)
        rel_pair_idx = rel_pair_idx[sorting_idx]
        sorted_relation_probs = relation_probs[sorting_idx]
        sorted_subject_probs = subject_probs[sorting_idx]
        sorted_object_probs = object_probs[sorting_idx]
        rel_labels = labels_per_image_r[sorting_idx]

        # Keep the first (best scored) occurrence of every triplet, and no triplet whose subject and object are the same box
        triplets = torch.cat((rel_pair_idx, rel_labels.unsqueeze(-1)), -1)
        _, idx, counts = torch.unique(triplets, dim=0, sorted=True, return_inverse=True, return_counts=True)
        _, ind_sorted = torch.sort(idx, stable=True)
        first_indices = ind_sorted[counts.cumsum(0) - counts]
        keep_triplet_mask = torch.zeros_like(rel_labels, dtype=torch.bool)
        keep_triplet_mask[first_indices] = True
        keep_triplet_mask &= rel_pair_idx[:, 0] != rel_pair_idx[:, 1]

        keep_indices = sorting_idx[keep_triplet_mask]
        selection_indices = keep_triplet_mask.nonzero().squeeze(-1)[:self.num_queries]
        if len(selection_indices) < self.num_queries:
            padding_count = self.num_queries - len(selection_indices)
            backup_indices = (~keep_triplet_mask).nonzero().squeeze(-1)[:padding_count]
            selection_indices = torch.cat([selection_indices, backup_indices], dim=0)

        # the queries the returned rows come from
        selected_queries = sorting_idx[selection_indices]
        rel_pair_idx = rel_pair_idx[selection_indices]
        subject_boxes = pred_boxes[rel_pair_idx[:, 0]].unsqueeze(0)
        object_boxes = pred_boxes[rel_pair_idx[:, 1]].unsqueeze(0)
        selected_subject_probs = sorted_subject_probs[selection_indices].unsqueeze(0)
        selected_object_probs = sorted_object_probs[selection_indices].unsqueeze(0)
        selected_relation_probs = sorted_relation_probs[selection_indices].unsqueeze(0)

        return subject_boxes, selected_subject_probs, object_boxes, selected_object_probs, selected_relation_probs, keep_indices, selected_queries

@DECODER_LAYER_REGISTRY.register()
class DiffusionDecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        d_model = cfg.MODEL.DECODER.HIDDEN_DIM
        n_heads = cfg.MODEL.DECODER.NHEADS
        n_levels = cfg.MODEL.ENCODER.TOTAL_NUM_FEATURE_LEVELS
        dropout = cfg.MODEL.DECODER.DROPOUT
        d_ffn = cfg.MODEL.DECODER.DIM_FEEDFORWARD
        activation = cfg.MODEL.DECODER.ACTIVATION
        n_points = 4

        # cross attention
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout_ca = nn.Dropout(dropout)
        self.norm_ca = nn.LayerNorm(d_model)

        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout_sa = nn.Dropout(dropout)
        self.norm_sa = nn.LayerNorm(d_model)

        # ffn
        self.linear_ffn1 = nn.Linear(d_model, d_ffn)
        self.activation = utils.get_activation_fn(activation)
        self.dropout_ffn1 = nn.Dropout(dropout)
        self.linear_ffn2 = nn.Linear(d_ffn, d_model)
        self.dropout_ffn2 = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def modulate(self, x, shift, scale):
        return x * (1 + scale) + shift

    @autocast('cuda', enabled=False)
    def forward(self,
                # for tgt
                tgt,  # nq, bs, d_model
                tgt_query_pos,  # pos for query. MLP(Sine(pos))
                tgt_query_sine_embed,  # pos for query. Sine(pos)
                tgt_key_padding_mask,
                tgt_reference_points,  # nq, bs, 4

                # for memory
                memory,  # hw, bs, d_model
                memory_key_padding_mask,
                memory_level_start_index,  # num_levels
                memory_spatial_shapes,  # bs, num_levels, 2
                memory_pos,  # pos for memory

                # sa
                self_attn_mask,  # mask used for self-attention
                cross_attn_mask,  # mask used for cross-attention

                time_conditioning,
                ):

        (
            sa_scale, sa_shift, sa_gate,
            ca_scale, ca_shift, ca_gate,
            ffn_scale, ffn_shift, ffn_gate,
        ) = time_conditioning.chunk(9, dim=-1)

        # self attention
        tgt_modulated = self.modulate(tgt, sa_shift, sa_scale)
        q = k = self.with_pos_embed(tgt_modulated, tgt_query_pos)
        tgt = tgt + sa_gate * self.dropout_sa(self.self_attn(q, k, tgt, attn_mask=self_attn_mask)[0])
        tgt = self.norm_sa(tgt)

        # cross attention
        tgt_modulated = self.modulate(tgt, ca_shift, ca_scale)
        tgt = tgt + ca_gate * self.dropout_ca(self.cross_attn(self.with_pos_embed(tgt_modulated, tgt_query_pos).transpose(0, 1),
                               tgt_reference_points.transpose(0, 1).contiguous(),
                               memory.transpose(0, 1), memory_spatial_shapes, memory_level_start_index,
                               memory_key_padding_mask).transpose(0, 1))
        tgt = self.norm_ca(tgt)

        # ffn
        tgt_modulated = self.modulate(tgt, ffn_shift, ffn_scale)
        tgt = tgt + ffn_gate * self.dropout_ffn2(self.linear_ffn2(self.dropout_ffn1(self.activation(self.linear_ffn1(tgt_modulated)))))
        tgt = self.norm_ffn(tgt)

        return tgt
