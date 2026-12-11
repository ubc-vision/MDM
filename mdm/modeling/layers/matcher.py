# ------------------------------------------------------------------------
# DINO
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DINO https://github.com/IDEA-Research/DINO by Feng Li and Hao Zhang.

# Modules to compute the matching cost and solve the corresponding LSAP.
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.amp import autocast
from detectron2.projects.point_rend.point_features import point_sample
from detectron2.utils.registry import Registry
from detectron2.data import MetadataCatalog

from mdm.modeling.layers.utils.box_ops import generalized_box_iou, box_cxcywh_to_xyxy, box_xyxy_to_cxcywh

MATCHER_REGISTRY = Registry("MATCHER")


# Compute the DICE loss, similar to generalized IOU for masks
def batch_dice_loss(inputs, targets):
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * torch.einsum("nc,mc->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss


batch_dice_loss_jit = torch.jit.script(batch_dice_loss)


def batch_sigmoid_ce_loss(inputs, targets):
    hw = inputs.shape[1]

    pos = F.binary_cross_entropy_with_logits(
        inputs, torch.ones_like(inputs), reduction="none"
    )
    neg = F.binary_cross_entropy_with_logits(
        inputs, torch.zeros_like(inputs), reduction="none"
    )

    loss = torch.einsum("nc,mc->nm", pos, targets) + torch.einsum(
        "nc,mc->nm", neg, (1 - targets)
    )

    return loss / hw


batch_sigmoid_ce_loss_jit = torch.jit.script(batch_sigmoid_ce_loss)


def sigmoid_prob(logits):
    # the 1e-8 in the focal cost is below half precision, so low precision logits are handled in float32
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return logits.sigmoid()


def focal_class_cost(out_prob, tgt_ids, alpha, gamma):
    neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
    pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
    return pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]


def giou_cost(out_bbox, tgt_bbox):
    return -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))


def sample_masks(out_mask, tgt_mask, point_coords):
    # get gt labels
    tgt_mask = point_sample(
        tgt_mask[:, None],
        point_coords.repeat(tgt_mask.shape[0], 1, 1),
        align_corners=False,
    ).squeeze(1)
    out_mask = point_sample(
        out_mask[:, None],
        point_coords.repeat(out_mask.shape[0], 1, 1),
        align_corners=False,
    ).squeeze(1)
    return out_mask, tgt_mask


def mask_costs(out_mask, tgt_mask):
    # If there's no annotations
    if out_mask.shape[0] == 0 or tgt_mask.shape[0] == 0:
        # Compute the focal loss between masks
        cost_mask = batch_sigmoid_ce_loss(out_mask, tgt_mask)
        # Compute the dice loss betwen masks
        cost_dice = batch_dice_loss(out_mask, tgt_mask)
    else:
        cost_mask = batch_sigmoid_ce_loss_jit(out_mask, tgt_mask)
        cost_dice = batch_dice_loss_jit(out_mask, tgt_mask)
    return cost_mask, cost_dice


def to_index_tensors(index, device):
    return (torch.as_tensor(index[0], dtype=torch.int64, device=device), torch.as_tensor(index[1], dtype=torch.int64, device=device))

class BaseMatcher(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cost_class = cfg.MODEL.LOSS.COST_CLASS
        self.cost_mask = cfg.MODEL.LOSS.COST_MASK
        self.cost_dice = cfg.MODEL.LOSS.COST_DICE
        self.cost_box = cfg.MODEL.LOSS.COST_BBOX
        self.cost_giou = cfg.MODEL.LOSS.COST_GIOU
        self.num_points = cfg.MODEL.LOSS.TRAIN_NUM_POINTS
        self.focal_alpha = cfg.MODEL.LOSS.FOCAL_ALPHA
        self.focal_gamma = cfg.MODEL.LOSS.FOCAL_GAMMA

    @torch.no_grad()
    def forward(self, outputs, targets, cost=["cls", "box", "mask"]):
        # Performs the matching
        #
        # Returns a list of size batch_size, containing tuples of (index_i, index_j) where:
        #     - index_i is the indices of the selected predictions (in order)
        #     - index_j is the indices of the corresponding selected targets (in order)
        # For each batch element, it holds:
        #     len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        return self.memory_efficient_forward(outputs, targets, cost)

    def __repr__(self, _repr_indent=4):
        head = "Matcher " + self.__class__.__name__
        body = [
            "cost_class: {}".format(self.cost_class),
            "cost_mask: {}".format(self.cost_mask),
            "cost_dice: {}".format(self.cost_dice),
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)


@MATCHER_REGISTRY.register()
class HungarianMatcher(BaseMatcher):
    @torch.no_grad()
    def memory_efficient_forward(self, outputs, targets, cost=["cls", "box", "mask"]):
        # More memory-friendly matching. Change cost to compute only certain loss in matching
        bs, num_queries = outputs["pred_logits"].shape[:2]

        indices = []

        # Iterate through batch size
        for b in range(bs):
            out_bbox = outputs["pred_boxes"][b]
            if 'box' in cost:
                tgt_bbox = targets[b]["boxes_xywh"]
                cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
                cost_giou = giou_cost(out_bbox, tgt_bbox)
            else:
                cost_bbox = torch.tensor(0).to(out_bbox)
                cost_giou = torch.tensor(0).to(out_bbox)

            if 'cls' in cost:
                out_prob = sigmoid_prob(outputs["pred_logits"][b])  # [num_queries, num_classes]
                tgt_ids = targets[b]["labels"]
                # focal loss
                cost_class = focal_class_cost(out_prob, tgt_ids, self.focal_alpha, self.focal_gamma)
            else:
                cost_class = torch.tensor(0).to(out_bbox)

            # Compute the classification cost. Contrary to the loss, we don't use the NLL,
            # but approximate it in 1 - proba[target class].
            # The 1 is a constant that doesn't change the matching, it can be ommitted.
            # cost_class = -out_prob[:, tgt_ids]
            if 'pred_masks' in outputs and 'mask' in cost:
                out_mask = outputs["pred_masks"][b]  # [num_queries, H_pred, W_pred]
                # gt masks are already padded when preparing target
                tgt_mask = targets[b]["bitmasks"].to(out_mask)

                # all masks share the same set of points for efficient matching!
                point_coords = torch.rand(1, self.num_points, 2, device=out_mask.device)
                out_mask, tgt_mask = sample_masks(out_mask, tgt_mask, point_coords)

                with autocast('cuda', enabled=False):
                    cost_mask, cost_dice = mask_costs(out_mask.float(), tgt_mask.float())

            else:
                cost_mask = torch.tensor(0).to(out_bbox)
                cost_dice = torch.tensor(0).to(out_bbox)

            # Final cost matrix
            C = (
                self.cost_mask * cost_mask
                + self.cost_class * cost_class
                + self.cost_dice * cost_dice
                + self.cost_box * cost_bbox
                + self.cost_giou * cost_giou
            )
            if C.dim() == 0:
                # no cost term selected: every assignment costs the same
                C = C.expand(num_queries, len(targets[b]["labels"]))
            C = C.reshape(num_queries, -1).cpu()
            indices.append(linear_sum_assignment(C))

        return [to_index_tensors(index, out_bbox.device) for index in indices]


@MATCHER_REGISTRY.register()
class SGHungarianMatcher(BaseMatcher):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.num_relation_classes = cfg.MODEL.DECODER.NUM_RELATION_CLASSES

        reweight = cfg.DATASETS.VISUAL_GENOME.REWEIGHT_RELATIONS
        if reweight:
            self.statistics = MetadataCatalog.get(cfg.DATASETS.TRAIN[0]).statistics
            beta = 0.9999
            effective_weights = 1.0 / (1.0 - torch.pow(beta, self.statistics['fg_rel_count'] + 1e-5))
            log_weights = torch.log(effective_weights)
            seen = torch.isfinite(log_weights)
            seen_weights = log_weights[:self.num_relation_classes][seen[:self.num_relation_classes]]

            if seen_weights.numel() > 0 and seen_weights.max() > seen_weights.min():
                w_min = seen_weights.min()
                w_max = seen_weights.max()
                alpha = self.focal_alpha + (0.9 - self.focal_alpha) * (log_weights - w_min) / (w_max - w_min)
                alpha[~seen] = 0.9
            else:
                alpha = torch.full_like(log_weights, self.focal_alpha)
            alpha[-1] = self.focal_alpha
        else:
            alpha = torch.ones(self.num_relation_classes + 1) * self.focal_alpha
        self.register_buffer('focal_alpha_vector', alpha)
        print("Initialized SGHungarianMatcher {} relation reweighting: {}".format("with" if reweight else "without", self.focal_alpha_vector))

    def get_box_from_center_coords(self, center_coords1, center_coords2):
        x_min = torch.min(center_coords1[..., 0], center_coords2[..., 0])
        y_min = torch.min(center_coords1[..., 1], center_coords2[..., 1])
        x_max = torch.max(center_coords1[..., 0], center_coords2[..., 0])
        y_max = torch.max(center_coords1[..., 1], center_coords2[..., 1])

        boxes = torch.stack([x_min, y_min, x_max, y_max], dim=-1)
        return box_xyxy_to_cxcywh(boxes)

    @torch.no_grad()
    def memory_efficient_forward(self, outputs, targets, cost=["cls", "box", "mask"]):
        bs, num_queries = outputs["pred_relation_logits"].shape[:2]
        device = outputs["pred_relation_logits"].device
        indices = []
        # Iterate through batch size
        for b in range(bs):
            tgt_relations = targets[b]['relations']

            out_subject_bbox = outputs["pred_subject_boxes"][b]
            out_object_bbox = outputs["pred_object_boxes"][b]
            out_relation_bbox = outputs["pred_relation_boxes"][b]
            out_subject_prob = sigmoid_prob(outputs["pred_subject_logits"][b])  # [num_queries, num_classes]
            out_object_prob = sigmoid_prob(outputs["pred_object_logits"][b])  # [num_queries, num_classes]
            out_relation_prob = sigmoid_prob(outputs["pred_relation_logits"][b])  # [num_queries, num_relations]

            tgt_subject_bbox = targets[b]["boxes_xywh"][tgt_relations[..., 0]]
            tgt_object_bbox = targets[b]["boxes_xywh"][tgt_relations[..., 1]]
            tgt_predicate_bbox = self.get_box_from_center_coords(tgt_subject_bbox[..., :2], tgt_object_bbox[..., :2])
            tgt_subject_ids = targets[b]["labels"][tgt_relations[..., 0]]
            tgt_object_ids = targets[b]["labels"][tgt_relations[..., 1]]
            tgt_relation_ids = tgt_relations[..., 2]

            if 'box' in cost:
                out_bboxes = (out_subject_bbox, out_object_bbox, out_relation_bbox)
                tgt_bboxes = (tgt_subject_bbox, tgt_object_bbox, tgt_predicate_bbox)
                cost_subject_bbox, cost_object_bbox, cost_predicate_bbox = [torch.cdist(out, tgt, p=1) for out, tgt in zip(out_bboxes, tgt_bboxes)]
                cost_subject_giou, cost_object_giou, cost_predicate_giou = [giou_cost(out, tgt) for out, tgt in zip(out_bboxes, tgt_bboxes)]
            else:
                cost_subject_bbox = cost_object_bbox = cost_predicate_bbox = torch.tensor(0).to(device)
                cost_subject_giou = cost_object_giou = cost_predicate_giou = torch.tensor(0).to(device)

            if 'cls' in cost:
                alpha_rel = self.focal_alpha_vector[..., :-1]
                cost_subject_class = focal_class_cost(out_subject_prob, tgt_subject_ids, self.focal_alpha, self.focal_gamma)
                cost_object_class = focal_class_cost(out_object_prob, tgt_object_ids, self.focal_alpha, self.focal_gamma)
                cost_relation_class = focal_class_cost(out_relation_prob, tgt_relation_ids, alpha_rel, self.focal_gamma)
            else:
                cost_subject_class = cost_object_class = cost_relation_class = torch.tensor(0).to(device)

            if 'pred_subject_masks' in outputs and 'mask' in cost:
                out_masks = [outputs["pred_%s_masks" % name][b] for name in ("subject", "object", "predicate")]  # [num_queries, H_pred, W_pred]

                # gt masks are already padded when preparing target
                tgt_masks = [targets[b]["%s_bitmasks" % name].to(out_mask) for name, out_mask in zip(("subject", "object", "predicate"), out_masks)]

                # all masks share the same set of points for efficient matching!
                point_coords = torch.rand(1, self.num_points, 2, device=out_masks[0].device)
                sampled_masks = [sample_masks(out_mask, tgt_mask, point_coords) for out_mask, tgt_mask in zip(out_masks, tgt_masks)]

                with autocast('cuda', enabled=False):
                    (
                        (cost_subject_mask, cost_subject_dice),
                        (cost_object_mask, cost_object_dice),
                        (cost_predicate_mask, cost_predicate_dice),
                    ) = [mask_costs(out_mask.float(), tgt_mask.float()) for out_mask, tgt_mask in sampled_masks]

            else:
                cost_subject_mask = torch.tensor(0).to(device)
                cost_subject_dice = torch.tensor(0).to(device)
                cost_object_mask = torch.tensor(0).to(device)
                cost_object_dice = torch.tensor(0).to(device)
                cost_predicate_mask = torch.tensor(0).to(device)
                cost_predicate_dice = torch.tensor(0).to(device)

            # Final cost matrix
            C = (
                self.cost_class * (cost_subject_class + cost_object_class + cost_relation_class)
                + self.cost_box * (cost_subject_bbox + cost_object_bbox + cost_predicate_bbox)
                + self.cost_giou * (cost_subject_giou + cost_object_giou + cost_predicate_giou)
                + self.cost_mask * (cost_subject_mask + cost_object_mask + cost_predicate_mask)
                + self.cost_dice * (cost_subject_dice + cost_object_dice + cost_predicate_dice)
            )
            if C.dim() == 0:
                # no cost term selected: every assignment costs the same
                C = C.expand(num_queries, tgt_relations.shape[0])
            indices.append(to_index_tensors(linear_sum_assignment(C.cpu()), device))
        return indices


def build_matcher(cfg):
    return MATCHER_REGISTRY.get(cfg.MODEL.LOSS.MATCHER)(cfg)
