import numpy as np
import fvcore.nn.weight_init as weight_init
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.init import normal_
from torch.amp import autocast
from detectron2.utils.registry import Registry
from detectron2.layers import Conv2d, get_norm

from mdm.modeling.layers.ops.modules import MSDeformAttn
from mdm.modeling.layers.utils.utils import get_clones, get_activation_fn
from mdm.modeling.layers.utils.positional_encoding import PositionEmbeddingSine

ENCODER_REGISTRY = Registry("ENCODER_REGISTRY")
ENCODER_LAYER_REGISTRY = Registry("ENCODER_LAYER_REGISTRY")


@ENCODER_REGISTRY.register()
class DeformableDetrEncoder(nn.Module):
    def __init__(self, cfg, input_shape):
        super().__init__()

        layer = build_encoder_layer(cfg)
        self.layers = get_clones(layer, cfg.MODEL.ENCODER.NUM_LAYERS)

        hidden_dim = cfg.MODEL.ENCODER.HIDDEN_DIM
        norm = cfg.MODEL.ENCODER.NORM
        self.feature_order = cfg.MODEL.ENCODER.FEATURE_ORDER

        features = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k, v in features]
        self.feature_channels = [v.channels for k, v in features]

        stride_sign = -1 if self.feature_order == "low2high" else 1
        transformer_features = [(k, v) for k, v in input_shape.items() if k in cfg.MODEL.ENCODER.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES]
        transformer_features = sorted(transformer_features, key=lambda x: stride_sign * x[1].stride)
        self.transformer_in_features = [k for k, v in transformer_features]  # starting from "res2" to "res5"
        transformer_in_channels = [v.channels for k, v in transformer_features]
        self.transformer_feature_strides = [v.stride for k, v in transformer_features]
        self.total_num_feature_levels = cfg.MODEL.ENCODER.TOTAL_NUM_FEATURE_LEVELS
        self.common_stride = cfg.MODEL.ENCODER.COMMON_STRIDE

        self.transformer_num_feature_levels = len(self.transformer_in_features)
        self.low_resolution_index = transformer_in_channels.index(max(transformer_in_channels))
        self.high_resolution_index = 0 if self.feature_order == 'low2high' else -1

        input_proj_list = [
            nn.Sequential(nn.Conv2d(in_channels, hidden_dim, kernel_size=1), nn.GroupNorm(32, hidden_dim))
            for in_channels in transformer_in_channels[::-1]
        ]
        # a single transformer level gets no projections for the additional downsampled levels
        if self.transformer_num_feature_levels > 1:
            # input projectino for downsample
            in_channels = max(transformer_in_channels)
            for _ in range(self.total_num_feature_levels - self.transformer_num_feature_levels):  # exclude the res2
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
        self.input_proj = nn.ModuleList(input_proj_list)

        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        self.pe_layer = PositionEmbeddingSine(hidden_dim // 2, normalize=True)

        self.mask_features = Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        weight_init.c2_xavier_fill(self.mask_features)
        # extra fpn levels
        min_stride = min(self.transformer_feature_strides)
        self.num_fpn_levels = max(int(np.log2(min_stride) - np.log2(self.common_stride)), 1)

        lateral_convs = []
        output_convs = []

        use_bias = norm == ""
        for idx, in_channels in enumerate(self.feature_channels[:self.num_fpn_levels]):
            lateral_norm = get_norm(norm, hidden_dim)
            output_norm = get_norm(norm, hidden_dim)

            lateral_conv = Conv2d(
                in_channels, hidden_dim, kernel_size=1, bias=use_bias, norm=lateral_norm
            )
            output_conv = Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=use_bias,
                norm=output_norm,
                activation=F.relu,
            )
            weight_init.c2_xavier_fill(lateral_conv)
            weight_init.c2_xavier_fill(output_conv)
            self.add_module(f"adapter_{idx + 1}", lateral_conv)
            self.add_module(f"layer_{idx + 1}", output_conv)

            lateral_convs.append(lateral_conv)
            output_convs.append(output_conv)
        # Place convs into top-down order (from low to high resolution)
        # to make the top-down computation in forward clearer.
        self.lateral_convs = lateral_convs[::-1]
        self.output_convs = output_convs[::-1]
        self.level_embed = nn.Parameter(torch.Tensor(self.total_num_feature_levels, hidden_dim))

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()
        normal_(self.level_embed)

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        return torch.stack([valid_ratio_w, valid_ratio_h], -1)

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                                          torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device), indexing='ij')
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H_)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W_)
            reference_points_list.append(torch.stack((ref_x, ref_y), -1))
        reference_points = torch.cat(reference_points_list, 1)
        return reference_points[:, :, None] * valid_ratios[:, None]

    def encode(self, src, spatial_shapes, level_start_index, valid_ratios, pos=None, padding_mask=None):
        output = src
        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=src.device)
        for layer in self.layers:
            output = layer(output, pos, reference_points, spatial_shapes, level_start_index, padding_mask)

        return output

    def transformer(self, srcs, masks, pos_embeds):
        # the given masks are only used when a level has a size that is not a multiple of 32, otherwise nothing is masked
        use_masks = masks is not None and any(src.size(2) % 32 or src.size(3) % 32 for src in srcs)
        if not use_masks:
            masks = [torch.zeros((x.size(0), x.size(2), x.size(3)), device=x.device, dtype=torch.bool) for x in srcs]
        # prepare input for encoder
        src_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
            _, _, h, w = src.shape
            spatial_shapes.append((h, w))
            src_flatten.append(src.flatten(2).transpose(1, 2))
            mask_flatten.append(mask.flatten(1))
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed_flatten.append(pos_embed + self.level_embed[lvl].view(1, 1, -1))
        src_flatten = torch.cat(src_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)

        # encoder
        memory = self.encode(src_flatten, spatial_shapes, level_start_index, valid_ratios, lvl_pos_embed_flatten, mask_flatten)

        return memory, spatial_shapes, level_start_index

    @autocast('cuda', enabled=False)
    def forward(self, features, masks=None):
        # features: multi-scale features from the backbone
        # masks: image mask
        # returns: enhanced multi-scale features and mask feature (1/4 resolution) for the decoder to produce binary mask
        # backbone features
        srcs = []
        pos = []
        # additional downsampled features
        srcsl = []
        posl = []
        if self.total_num_feature_levels > self.transformer_num_feature_levels:
            src = features[self.transformer_in_features[self.low_resolution_index]].float()
            for lvl in range(self.transformer_num_feature_levels, self.total_num_feature_levels):
                src = self.input_proj[lvl](src)
                srcsl.append(src)
                posl.append(self.pe_layer(src))
        srcsl = srcsl[::-1]
        # Reverse feature maps
        for idx, f in enumerate(self.transformer_in_features[::-1]):
            x = features[f].float()  # deformable detr does not support half precision
            srcs.append(self.input_proj[idx](x))
            pos.append(self.pe_layer(x))
        if self.feature_order == 'low2high':
            srcs = srcs + srcsl
            pos = pos + posl
        else:
            srcs = srcsl + srcs
            pos = posl + pos
        memory, spatial_shapes, level_start_index = self.transformer(srcs, masks, pos)
        bs = memory.shape[0]

        levels = torch.split(memory, spatial_shapes.prod(1).tolist(), dim=1)
        out = [z.transpose(1, 2).view(bs, -1, h, w) for z, (h, w) in zip(levels, spatial_shapes.tolist())]

        # append `out` with extra FPN levels
        # Reverse feature maps into top-down order (from low to high resolution)
        for idx, f in enumerate(self.in_features[:self.num_fpn_levels][::-1]):
            x = features[f].float()
            cur_fpn = self.lateral_convs[idx](x)
            # Following FPN implementation, we use nearest upsampling here
            fpn = cur_fpn + F.interpolate(out[self.high_resolution_index], size=cur_fpn.shape[-2:], mode="bilinear", align_corners=False)
            out.append(self.output_convs[idx](fpn))
        multi_scale_features = out[:self.total_num_feature_levels]
        return self.mask_features(out[-1]), out[0], multi_scale_features


@ENCODER_LAYER_REGISTRY.register()
class MSDeformAttnTransformerEncoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        d_model = cfg.MODEL.ENCODER.HIDDEN_DIM
        n_levels = cfg.MODEL.ENCODER.TOTAL_NUM_FEATURE_LEVELS
        n_heads = cfg.MODEL.ENCODER.NHEADS
        dropout = cfg.MODEL.ENCODER.DROPOUT
        d_ffn = cfg.MODEL.ENCODER.DIM_FEEDFORWARD
        activation = cfg.MODEL.ENCODER.ACTIVATION
        n_points = 4

        # self attention
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = get_activation_fn(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src):
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def forward(self, src, pos, reference_points, spatial_shapes, level_start_index, padding_mask=None):
        # self attention
        src2 = self.self_attn(self.with_pos_embed(src, pos), reference_points, src, spatial_shapes, level_start_index, padding_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # ffn
        src = self.forward_ffn(src)

        return src


def build_encoder(cfg, **kwargs):
    return ENCODER_REGISTRY.get(cfg.MODEL.ENCODER.NAME)(cfg, **kwargs)


def build_encoder_layer(cfg):
    return ENCODER_LAYER_REGISTRY.get(cfg.MODEL.ENCODER.LAYER)(cfg)
