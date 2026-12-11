import torch
import torch.nn.functional as F
from torch import nn

from detectron2.projects.point_rend.point_features import (
    get_uncertain_point_coords_with_randomness,
    point_sample,
)
from detectron2.utils.registry import Registry
from detectron2.data import MetadataCatalog

from mdm.modeling.layers.utils.misc import nested_tensor_from_tensor_list
from mdm.modeling.layers.utils.box_ops import generalized_box_iou, box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from mdm.modeling.layers.matcher import build_matcher
from mdm.modeling.layers.diffusion import build_schedule

CRITERION_REGISTRY = Registry("CRITERION")


def _focal_ce(inputs, targets, gamma):
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    return ce_loss * ((1 - p_t) ** gamma)


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha=0.25, gamma=2):
    # Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
    # inputs are the predictions, targets has the same shape (1 for the positive class, 0 for the negative class).
    # alpha balances positive vs negative examples (no weighting if it is negative),
    # gamma balances easy vs hard examples.
    loss = _focal_ce(inputs, targets, gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes


def sigmoid_focal_loss_relation(inputs, targets, num_boxes, alpha, gamma=2):
    loss = _focal_ce(inputs, targets, gamma)

    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes


def dice_loss(inputs, targets, num_masks: float):
    # DICE loss, similar to generalized IOU for masks.
    # inputs are the predicted logits, targets has the same shape (1 for the positive class, 0 for the negative class).
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks

dice_loss_jit = torch.jit.script(dice_loss)


def sigmoid_ce_loss(inputs, targets, num_masks: float):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    return loss.mean(1).sum() / num_masks

sigmoid_ce_loss_jit = torch.jit.script(sigmoid_ce_loss)


def masked_dice_loss(inputs, targets, weights, num_masks):
    inputs = inputs.sigmoid()
    numerator = 2 * (inputs * targets * weights).sum(-1)
    denominator = (inputs * weights).sum(-1) + (targets * weights).sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


def masked_sigmoid_ce_loss(inputs, targets, weights, num_masks):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = (loss * weights).sum(1) / weights.sum(1).clamp(min=1)

    return loss.sum() / num_masks


def calculate_uncertainty(logits):
    # Uncertainty is the L1 distance between 0.0 and the logit prediction, negated,
    # so that the most uncertain locations have the highest score.
    # logits: (R, 1, ...), where R is the total number of predicted masks in all images.
    assert logits.shape[1] == 1
    return -torch.abs(logits)


def _classes_onehot(src_logits, idx, target_classes_o, no_object_class):
    target_classes = torch.full(src_logits.shape[:2], no_object_class, dtype=torch.int64, device=src_logits.device)
    target_classes[idx] = target_classes_o

    target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
                                        dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
    target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

    return target_classes_onehot[:, :, :-1]


def _box_losses(src_boxes, target_boxes):
    # target boxes are expected in format (center_x, center_y, w, h), normalized by the image size
    loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none').sum()
    loss_giou = (1 - torch.diag(generalized_box_iou(
        box_cxcywh_to_xyxy(src_boxes),
        box_cxcywh_to_xyxy(target_boxes)))).sum()
    return loss_bbox, loss_giou


class CriterionBase(nn.Module):
    def __init__(self, cfg, losses):
        super().__init__()

        self.num_classes = cfg.MODEL.DECODER.NUM_CLASSES
        self.matcher = build_matcher(cfg)

        self.weight_dict = self._build_weight_dict(cfg)
        self.eos_coef = cfg.MODEL.LOSS.NO_OBJECT_WEIGHT
        self.losses = losses
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

        # pointwise mask loss parameters
        self.num_points = cfg.MODEL.LOSS.TRAIN_NUM_POINTS
        self.oversample_ratio = cfg.MODEL.LOSS.OVERSAMPLE_RATIO
        self.importance_sample_ratio = cfg.MODEL.LOSS.IMPORTANCE_SAMPLE_RATIO
        self.focal_alpha = cfg.MODEL.LOSS.FOCAL_ALPHA

        self.box_schedule = build_schedule(cfg.MODEL.DIFFUSION.PARAMETERS.BOX)
        self.label_schedule = build_schedule(cfg.MODEL.DIFFUSION.PARAMETERS.LABEL)
        self.mask_schedule = build_schedule(cfg.MODEL.DIFFUSION.PARAMETERS.MASK)

    @staticmethod
    def _build_weight_dict(cfg):
        weight_dict = {
            "loss_ce": cfg.MODEL.LOSS.CLASS_WEIGHT,
            "loss_mse_label": cfg.MODEL.LOSS.CLASS_WEIGHT,
            "loss_mask": cfg.MODEL.LOSS.MASK_WEIGHT,
            "loss_dice": cfg.MODEL.LOSS.DICE_WEIGHT,
            "loss_bbox": cfg.MODEL.LOSS.BBOX_WEIGHT,
            "loss_giou": cfg.MODEL.LOSS.GIOU_WEIGHT,
            "loss_mse_bbox": cfg.MODEL.LOSS.BBOX_WEIGHT,
            "loss_mse_mask": cfg.MODEL.LOSS.MASK_WEIGHT,
        }

        weight_dict.update({k + '_interm': v for k, v in weight_dict.items()})
        weight_dict.update({k + '_dn': v for k, v in weight_dict.items()})
        aux_weight_dict = {}
        for i in range(cfg.MODEL.DECODER.NUM_LAYERS):
            aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)
        return weight_dict

    @staticmethod
    def _add_diffusion_losses(losses, loss_diffusion, suffix):
        if len(loss_diffusion) > 0:
            losses.update({k + suffix: v for k, v in loss_diffusion.items()})

    def _point_mask_losses(self, src_masks, target_masks, num_masks, padding=None):
        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                calculate_uncertainty,
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1)
            if padding is not None:
                # border mode: outside the tensor counts as the nearest pixel, so padding at the edge is not blended with zeros
                point_weights = (point_sample(padding, point_coords, align_corners=False, padding_mode="border").squeeze(1) < 0.5).to(point_labels)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        if padding is not None:
            return (masked_sigmoid_ce_loss(point_logits, point_labels, point_weights, num_masks),
                    masked_dice_loss(point_logits, point_labels, point_weights, num_masks))
        return sigmoid_ce_loss_jit(point_logits, point_labels, num_masks), dice_loss_jit(point_logits, point_labels, num_masks)

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_masks):
        loss_map = {
            'labels': self.loss_labels,
            'masks': self.loss_masks,
            'boxes': self.loss_boxes,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_masks)

    def forward(self, outputs, targets, num_masks, indices=None, return_indices=False):
        if indices is None:
            indices = self.matcher(outputs, targets)

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks))

        for k in losses:
            if k in self.weight_dict:
                losses[k] *= self.weight_dict[k]

        if return_indices:
            return losses, indices
        return losses

    def __repr__(self):
        head = "Criterion " + self.__class__.__name__
        body = [
            "matcher: {}".format(self.matcher.__repr__(_repr_indent=8)),
            "losses: {}".format(self.losses),
            "weight_dict: {}".format(self.weight_dict),
            "num_classes: {}".format(self.num_classes),
            "eos_coef: {}".format(self.eos_coef),
            "num_points: {}".format(self.num_points),
            "oversample_ratio: {}".format(self.oversample_ratio),
            "importance_sample_ratio: {}".format(self.importance_sample_ratio),
        ]
        _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)


@CRITERION_REGISTRY.register()
class DiffusionCriterion(CriterionBase):
    def __init__(self, cfg):
        super().__init__(cfg, ["labels", "masks", "boxes"])

    def loss_labels(self, outputs, targets, indices, num_boxes):
        if 'pred_logits' not in outputs:
            return {}
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes_onehot = _classes_onehot(src_logits, idx, target_classes_o, self.num_classes)
        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha) * src_logits.shape[1]
        losses = {'loss_ce': loss_ce}

        # Compute MSE loss only to matched
        loss_diffusion = self.label_schedule.compute_loss(src_logits[idx].sigmoid(), target_classes_onehot[idx], num_boxes)
        self._add_diffusion_losses(losses, loss_diffusion, '_label')

        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        if 'pred_boxes' not in outputs:
            return {}
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes_xywh'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox, loss_giou = _box_losses(src_boxes, target_boxes)
        losses = {'loss_bbox': loss_bbox / num_boxes, 'loss_giou': loss_giou / num_boxes}

        # Compute mse loss only to matched
        loss_diffusion = self.box_schedule.compute_loss(src_boxes, target_boxes, num_boxes)
        self._add_diffusion_losses(losses, loss_diffusion, '_bbox')

        return losses

    def loss_masks(self, outputs, targets, indices, num_masks):
        if "pred_masks" not in outputs:
            return {}

        src_idx = self._get_src_permutation_idx(indices)
        src_masks = outputs["pred_masks"][src_idx]
        target_masks = torch.cat([t["bitmasks"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        src_masks = src_masks[:, None]
        target_masks = target_masks[:, None]
        loss_mask, loss_dice = self._point_mask_losses(src_masks, target_masks, num_masks)
        losses = {"loss_mask": loss_mask, "loss_dice": loss_dice}

        if 'bitmasks_interpolated' in targets[0]:
            target_masks_interpolate = torch.cat([t["bitmasks_interpolated"][i] for t, (_, i) in zip(targets, indices)], dim=0)
            target_masks_interpolate = target_masks_interpolate[:, None]
            loss_diffusion = self.mask_schedule.compute_loss(src_masks.sigmoid().flatten(-2), target_masks_interpolate.flatten(-2), num_masks)
            self._add_diffusion_losses(losses, loss_diffusion, '_mask')

        return losses


@CRITERION_REGISTRY.register()
class SceneGraphDiffusionCriterion(CriterionBase):
    def __init__(self, cfg):
        super().__init__(cfg, ["labels", "boxes", "masks"])

        self.num_relation_classes = cfg.MODEL.DECODER.NUM_RELATION_CLASSES
        reweight_relations = cfg.DATASETS.VISUAL_GENOME.REWEIGHT_RELATIONS
        undersample_param = cfg.DATASETS.VISUAL_GENOME.UNDERSAMPLE_PARAM
        oversample_param = cfg.DATASETS.VISUAL_GENOME.OVERSAMPLE_PARAM
        self.relation_multplier = cfg.MODEL.DECODER.RELATION_MULTIPLIER

        if reweight_relations:
            fg_rel_count = MetadataCatalog.get(cfg.DATASETS.TRAIN[0]).statistics['fg_rel_count']
            empty_rel_weight = fg_rel_count / fg_rel_count.sum()
            empty_rel_weight = torch.maximum((oversample_param / (empty_rel_weight + 1e-5)).sqrt(), torch.ones_like(empty_rel_weight))
            empty_rel_weight = torch.pow(empty_rel_weight, undersample_param)
            empty_rel_weight[-1] = self.eos_coef

            beta = 0.9999
            effective_weights = 1.0 / (1.0 - torch.pow(beta, fg_rel_count + 1e-5))
            log_weights = torch.log(effective_weights)
            w_min = log_weights[:self.num_relation_classes].min()
            w_max = log_weights[:self.num_relation_classes].max()
            alpha = self.focal_alpha + (0.9 - self.focal_alpha) * (log_weights - w_min) / (w_max - w_min)
        else:
            empty_rel_weight = torch.ones(self.num_relation_classes + 1)
            empty_rel_weight[-1] = self.eos_coef
            alpha = torch.ones(self.num_relation_classes + 1) * self.focal_alpha
        self.register_buffer('empty_rel_weight', empty_rel_weight)
        self.register_buffer('focal_alpha_vector', alpha)
        print(self.empty_rel_weight, self.focal_alpha_vector)

    def get_box_from_center_coords(self, center_coords1, center_coords2):
        x_min = torch.min(center_coords1[..., 0], center_coords2[..., 0])
        y_min = torch.min(center_coords1[..., 1], center_coords2[..., 1])
        x_max = torch.max(center_coords1[..., 0], center_coords2[..., 0])
        y_max = torch.max(center_coords1[..., 1], center_coords2[..., 1])

        boxes = torch.stack([x_min, y_min, x_max, y_max], dim=-1)
        return box_xyxy_to_cxcywh(boxes)

    def loss_masks(self, outputs, targets, indices, num_masks):
        if "pred_subject_masks" not in outputs:
            return {}

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)

        loss_mask, loss_dice = [], []
        for pred_key, tgt_key in zip(['pred_subject_masks', 'pred_object_masks', 'pred_predicate_masks'], ['subject_bitmasks', 'object_bitmasks', 'predicate_bitmasks']):
            src_masks = outputs[pred_key][src_idx]
            masks = [t[tgt_key] for t in targets]

            target_masks, padding = nested_tensor_from_tensor_list(masks).decompose()
            has_padding = any(m.shape[-2:] != target_masks.shape[-2:] for m in masks)
            target_masks = target_masks.to(src_masks)
            target_masks = target_masks[tgt_idx]
            point_padding = padding[tgt_idx[0]][:, None].to(src_masks) if has_padding else None

            src_masks = src_masks[:, None]
            target_masks = target_masks[:, None]

            point_loss_mask, point_loss_dice = self._point_mask_losses(src_masks, target_masks, num_masks, point_padding)
            loss_mask.append(point_loss_mask)
            loss_dice.append(point_loss_dice)
            del src_masks
            del target_masks

        losses = {
            "loss_mask": torch.stack(loss_mask).sum(),
            "loss_dice": torch.stack(loss_dice).sum(),
        }
        return losses

    def loss_labels(self, outputs, targets, indices, num_boxes):
        if 'pred_subject_logits' not in outputs:
            return {}

        src_subject_logits = outputs['pred_subject_logits']
        src_object_logits = outputs['pred_object_logits']
        src_relation_logits = outputs['pred_relation_logits']

        idx = self._get_src_permutation_idx(indices)

        target_subject_classes_o = torch.cat([t["labels"][t["relations"][J][..., 0]] for t, (_, J) in zip(targets, indices)])
        target_subject_classes_onehot = _classes_onehot(src_subject_logits, idx, target_subject_classes_o, self.num_classes)
        loss_subject_ce = sigmoid_focal_loss(src_subject_logits, target_subject_classes_onehot, num_boxes, alpha=self.focal_alpha) * src_subject_logits.shape[1]

        target_object_classes_o = torch.cat([t["labels"][t["relations"][J][..., 1]] for t, (_, J) in zip(targets, indices)])
        target_object_classes_onehot = _classes_onehot(src_object_logits, idx, target_object_classes_o, self.num_classes)
        loss_object_ce = sigmoid_focal_loss(src_object_logits, target_object_classes_onehot, num_boxes, alpha=self.focal_alpha) * src_object_logits.shape[1]

        target_relation_classes_o = torch.cat([t["relations"][J][..., 2] for t, (_, J) in zip(targets, indices)])
        target_relation_classes_onehot = _classes_onehot(src_relation_logits, idx, target_relation_classes_o, self.num_relation_classes)
        loss_relation_ce = sigmoid_focal_loss_relation(src_relation_logits, target_relation_classes_onehot, num_boxes, alpha=self.focal_alpha_vector[None, None, :-1]) * src_relation_logits.shape[1]

        losses = {'loss_ce': loss_subject_ce + loss_object_ce + loss_relation_ce}

        idx_scaled = (idx[0], idx[1] // self.relation_multplier)
        loss_subject_diffusion = self.label_schedule.compute_loss(src_subject_logits[idx_scaled].sigmoid(), target_subject_classes_onehot[idx_scaled], num_boxes)
        loss_object_diffusion = self.label_schedule.compute_loss(src_object_logits[idx_scaled].sigmoid(), target_object_classes_onehot[idx_scaled], num_boxes)
        loss_relation_diffusion = self.label_schedule.compute_loss(src_relation_logits[idx_scaled].sigmoid(), target_relation_classes_onehot[idx_scaled], num_boxes)
        if len(loss_subject_diffusion) > 0:
            loss_diffusion = loss_subject_diffusion['loss_mse'] + loss_object_diffusion['loss_mse'] + loss_relation_diffusion['loss_mse']
            losses['loss_mse_label'] = loss_diffusion
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        if 'pred_subject_boxes' not in outputs:
            return {}

        idx = self._get_src_permutation_idx(indices)

        src_subject_boxes = outputs['pred_subject_boxes'][idx]
        src_object_boxes = outputs['pred_object_boxes'][idx]
        src_predicate_boxes = outputs['pred_relation_boxes'][idx]

        target_subject_boxes = torch.cat([t['boxes_xywh'][t["relations"][i][..., 0]] for t, (_, i) in zip(targets, indices)], dim=0)
        target_object_boxes = torch.cat([t['boxes_xywh'][t["relations"][i][..., 1]] for t, (_, i) in zip(targets, indices)], dim=0)
        target_predicate_boxes = self.get_box_from_center_coords(target_subject_boxes[..., :2], target_object_boxes[..., :2])

        loss_subject_bbox, loss_subject_giou = _box_losses(src_subject_boxes, target_subject_boxes)
        loss_object_bbox, loss_object_giou = _box_losses(src_object_boxes, target_object_boxes)
        loss_predicate_bbox, loss_predicate_giou = _box_losses(src_predicate_boxes, target_predicate_boxes)
        losses = {
            'loss_bbox': (loss_subject_bbox + loss_object_bbox + loss_predicate_bbox) / num_boxes,
            'loss_giou': (loss_subject_giou + loss_object_giou + loss_predicate_giou) / num_boxes,
        }

        loss_subject_diffusion = self.box_schedule.compute_loss(src_subject_boxes, target_subject_boxes, num_boxes)
        loss_object_diffusion = self.box_schedule.compute_loss(src_object_boxes, target_object_boxes, num_boxes)
        if len(loss_subject_diffusion) > 0:
            loss_diffusion = loss_subject_diffusion['loss_mse'] + loss_object_diffusion['loss_mse']
            losses['loss_mse_bbox'] = loss_diffusion
        return losses


def build_criterion(cfg):
    return CRITERION_REGISTRY.get(cfg.MODEL.LOSS.NAME)(cfg)
