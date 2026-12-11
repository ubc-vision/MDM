import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import roi_align
from detectron2.structures import Boxes, pairwise_iou
from mdm.modeling.layers.utils.box_ops import box_xyxy_to_cxcywh, box_cxcywh_to_xyxy


# Very simple multi-layer perceptron
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class SinusoidalTimeEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        half_dim = self.dim // 2
        log_scale = math.log(10000) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=time.device) * -log_scale)
        embeddings = time[:, None] * freqs[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)


class FourierBoxEncoder(nn.Module):
    def __init__(self, num_frequencies=8, out_dim=256):
        super().__init__()
        self.num_frequencies = num_frequencies
        in_dim = 4 * 2 * num_frequencies
        self.proj = MLP(in_dim, out_dim, out_dim, 3)

    def forward(self, boxes):
        # boxes: (B, N, 4) in [0,1], format: (x_center, y_center, w, h)
        # returns: (B, N, D)
        B, N, _ = boxes.shape

        freqs = 2 ** torch.arange(
            self.num_frequencies,
            device=boxes.device,
            dtype=boxes.dtype
        )  # (K,)

        # (B, N, 4, K)
        angles = boxes.unsqueeze(-1) * freqs * math.pi

        sin = torch.sin(angles)
        cos = torch.cos(angles)

        # (B, N, 4, 2K)
        enc = torch.cat([sin, cos], dim=-1)

        # flatten last two dims
        enc = enc.view(B, N, -1)

        return self.proj(enc)


def roi_align_mask(masks, boxes, output_size):
    B, Q, H, W = masks.shape
    boxes = box_cxcywh_to_xyxy(boxes)
    boxes = boxes.clamp(min=0.0, max=1.0)
    mask_size = torch.as_tensor([W, H, W, H], dtype=torch.float, device=masks.device)
    boxes = boxes * mask_size[None, None, :]

    masks_flat = masks.view(B * Q, 1, H, W)
    boxes_flat = boxes.view(B * Q, 4)

    batch_idx = torch.arange(B, device=masks.device).repeat_interleave(Q)
    roi_boxes = torch.cat([batch_idx[:, None].float(), boxes_flat.float()], dim=1)

    pooled = roi_align(
        masks_flat,
        roi_boxes,
        output_size=output_size,
        spatial_scale=1.0,
        aligned=True
    )

    return pooled.view(B, Q, output_size[0], output_size[1])


class ROIlMaskEncoder(nn.Module):
    def __init__(self, cfg, input_shape):
        super().__init__()

        self.pooler_resolution = 48

        d_model = cfg.MODEL.DECODER.HIDDEN_DIM
        self.net = nn.Sequential(
            # 256 -> 64
            nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1),   # 56 -> 28
            nn.GroupNorm(8, 64),
            nn.SiLU(),

            # 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 28 -> 14
            nn.GroupNorm(8, 128),
            nn.SiLU(),

            # 128 -> 256
            nn.Conv2d(128, d_model, kernel_size=3, stride=2, padding=1),  # 14 -> 7
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        self.pool = nn.Linear((self.pooler_resolution//8)**2 * d_model, d_model)

    def forward(self, masks, boxes, expand_factor=1.5):
        B, Q, H, W = masks.shape

        # Expand boxes by the specified factor to create a larger area for the mask to focus on
        xc, yc, w, h = boxes.unbind(-1)
        w = w * expand_factor
        h = h * expand_factor
        boxes_expanded = torch.stack([xc, yc, w, h], dim=-1)

        pooled_masks = roi_align_mask(masks, boxes_expanded, output_size=(self.pooler_resolution, self.pooler_resolution))
        pooled_masks = pooled_masks.view(B*Q, 1, self.pooler_resolution, self.pooler_resolution)
        x = self.net(pooled_masks)
        x = self.pool(x.flatten(1))
        return x.view(B, Q, -1)


def get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    if activation == "prelu":
        return nn.PReLU()
    if activation == "selu":
        return F.selu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1/x2)


def gen_sineembed_for_position(pos_tensor):
    scale = 2 * math.pi
    dim_t = torch.arange(128, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / 128)

    def sine_embed(coordinate):
        pos = (coordinate * scale)[:, :, None] / dim_t
        return torch.stack((pos[:, :, 0::2].sin(), pos[:, :, 1::2].cos()), dim=3).flatten(2)

    pos_x = sine_embed(pos_tensor[:, :, 0])
    pos_y = sine_embed(pos_tensor[:, :, 1])
    if pos_tensor.size(-1) != 4:
        raise ValueError("Unknown pos_tensor shape(-1):{}".format(pos_tensor.size(-1)))
    pos_w = sine_embed(pos_tensor[:, :, 2])
    pos_h = sine_embed(pos_tensor[:, :, 3])
    return torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)


def get_random_boxes(N, device="cpu"):
    boxes_xyxy = torch.rand(N, 4, device=device)
    boxes_xyxy = torch.cat([
        torch.min(boxes_xyxy[:, :2], boxes_xyxy[:, 2:]),
        torch.max(boxes_xyxy[:, :2], boxes_xyxy[:, 2:])
    ], -1)

    boxes_xywh = box_xyxy_to_cxcywh(boxes_xyxy)
    boxes_xywh[..., 2:] = boxes_xywh[..., 2:].clamp(min=1e-3, max=1.0)

    return boxes_xywh


def get_detection_diffusion_inputs(targets, num_queries, num_classes, device):
    target_labels, target_boxes = [], []
    for target in targets:
        gt_boxes = target['boxes_xywh']
        gt_labels = target['labels']
        num_background = num_queries - gt_boxes.shape[0]
        bg_boxes = get_random_boxes(num_background, device=device)
        bg_labels = torch.full((num_background,), num_classes, dtype=torch.long, device=device)

        shuffle_indices = torch.randperm(num_queries)
        target_boxes.append(torch.cat([gt_boxes, bg_boxes], dim=0)[shuffle_indices])
        target_labels.append(torch.cat([gt_labels, bg_labels], dim=0)[shuffle_indices])

    return torch.stack(target_labels), torch.stack(target_boxes)


def get_scenegraph_diffusion_inputs(targets, num_queries, num_classes, num_relations, device):
    # subject labels, subject boxes, object labels, object boxes, relation labels
    outputs = [[] for _ in range(5)]
    for target in targets:
        gt_relations = target['relations']

        subject_indices, object_indices = gt_relations[..., 0], gt_relations[..., 1]
        positive_subject_labels, positive_subject_boxes_xywh = target['labels'][subject_indices], target['boxes_xywh'][subject_indices]
        positive_object_labels, positive_object_boxes_xywh = target['labels'][object_indices], target['boxes_xywh'][object_indices]
        positive_relation_labels = gt_relations[..., 2]

        num_negative_samples = num_queries - len(gt_relations)
        negative_boxes = get_random_boxes(num_negative_samples, device=device)
        negative_boxes_xyxy = box_cxcywh_to_xyxy(negative_boxes)
        ious = pairwise_iou(Boxes(negative_boxes_xyxy), Boxes(negative_boxes_xyxy))
        ious[torch.eye(len(ious)).bool()] = 0
        negative_proposal_idxs_nonzero = ious.nonzero()
        negative_proposal_perm = torch.randperm(len(negative_proposal_idxs_nonzero))[:num_negative_samples]
        negative_proposal_idxs = negative_proposal_idxs_nonzero[negative_proposal_perm]

        # Fewer overlapping pairs than negatives needed (always the case for a single negative box): top up with
        # random pairs of different boxes (the same box if there is only one) so every negative gets a subject and an object.
        num_missing = num_negative_samples - len(negative_proposal_idxs)
        if num_missing > 0:
            extra_subjects = torch.randint(num_negative_samples, (num_missing,), device=negative_proposal_idxs.device)
            extra_offsets = torch.randint(1, max(num_negative_samples, 2), (num_missing,), device=negative_proposal_idxs.device)
            extra_idxs = torch.stack([extra_subjects, (extra_subjects + extra_offsets) % num_negative_samples], dim=1)
            negative_proposal_idxs = torch.cat([negative_proposal_idxs, extra_idxs])

        negative_subject_labels, negative_subject_boxes_xywh = torch.full((num_negative_samples,), num_classes).long().to(positive_subject_labels.device), negative_boxes[negative_proposal_idxs[:, 0]]
        negative_object_labels, negative_object_boxes_xywh = torch.full((num_negative_samples,), num_classes).long().to(positive_object_labels.device), negative_boxes[negative_proposal_idxs[:, 1]]
        negative_relation_labels = torch.full((num_negative_samples,), num_relations).long().to(positive_relation_labels.device)

        positives = [positive_subject_labels, positive_subject_boxes_xywh, positive_object_labels, positive_object_boxes_xywh, positive_relation_labels]
        negatives = [negative_subject_labels, negative_subject_boxes_xywh, negative_object_labels, negative_object_boxes_xywh, negative_relation_labels]
        combined = [torch.cat([positive, negative], 0) for positive, negative in zip(positives, negatives)]

        perms = torch.randperm(len(combined[0]))
        for output, values in zip(outputs, combined):
            output.append(values[perms])

    return tuple(torch.stack(output) for output in outputs)


def replace_input_with_gt_boxes(targets, input_boxes, gt_indices, num_classes, return_masks=False, mask_shape=None):
    output_labels = torch.full((input_boxes.shape[0], input_boxes.shape[1]), num_classes, dtype=torch.long, device=input_boxes.device)
    output_boxes = input_boxes.clone()
    if return_masks:
        output_masks = torch.zeros((input_boxes.shape[0], input_boxes.shape[1], mask_shape[0], mask_shape[1]), dtype=torch.float32, device=input_boxes.device)
    for idx, (target, indices) in enumerate(zip(targets, gt_indices)):
        gt_boxes = target['boxes_xywh']
        gt_labels = target['labels']

        output_boxes[idx][indices[0]] = gt_boxes[indices[1]]
        output_labels[idx][indices[0]] = gt_labels[indices[1]]
        if return_masks:
            gt_masks_interpolate = target['bitmasks_interpolated']
            if len(gt_masks_interpolate) > 0:
                output_masks[idx][indices[0]] = gt_masks_interpolate[indices[1]]

    if return_masks:
        return output_labels, output_boxes, output_masks
    else:
        return output_labels, output_boxes


def replace_scenegraph_input_with_gt_mult_combined(targets, input_boxes, gt_indices, num_classes, num_relations):
    input_subject_boxes, input_object_boxes = input_boxes
    batch_query_shape = input_subject_boxes.shape[:2]
    output_subject_labels = torch.full(batch_query_shape, num_classes, dtype=torch.long, device=input_subject_boxes.device)
    output_object_labels = torch.full(batch_query_shape, num_classes, dtype=torch.long, device=input_subject_boxes.device)
    output_relation_labels = torch.full(batch_query_shape, num_relations, dtype=torch.long, device=input_subject_boxes.device)
    output_subject_boxes = input_subject_boxes.clone()
    output_object_boxes = input_object_boxes.clone()

    for idx, (target, indices) in enumerate(zip(targets, gt_indices)):
        relations = target['relations'][indices[1]]

        gt_boxes = target['boxes_xywh']
        gt_labels = target['labels']

        output_subject_boxes[idx][indices[0]] = gt_boxes[relations[..., 0]]
        output_object_boxes[idx][indices[0]] = gt_boxes[relations[..., 1]]
        output_subject_labels[idx][indices[0]] = gt_labels[relations[..., 0]]
        output_object_labels[idx][indices[0]] = gt_labels[relations[..., 1]]
        output_relation_labels[idx][indices[0]] = relations[..., 2]

    return output_subject_labels, output_subject_boxes, output_object_labels, output_object_boxes, output_relation_labels
