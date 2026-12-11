import torch
import torch.nn.functional as F
from torch import nn

from detectron2.modeling import META_ARCH_REGISTRY, build_backbone
from detectron2.structures import Boxes, ImageList, Instances, pairwise_iou
from detectron2.layers import move_device_like, batched_nms
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.utils.memory import retry_if_cuda_oom
from detectron2.data import MetadataCatalog

from mdm.modeling.layers.encoder import build_encoder
from mdm.modeling.layers.decoder import build_decoder
from mdm.modeling.layers.utils.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh


def box_masks(boxes, h, w, h_pad, w_pad, device):
    masks = torch.zeros((len(boxes), h, w), dtype=torch.float, device=device)
    for idx, box in enumerate(boxes):
        box_x1, box_y1, box_x2, box_y2 = box.unbind(-1)
        x_min = int(max(box_x1, 0))
        y_min = int(max(box_y1, 0))
        x_max = int(min(box_x2, w))
        y_max = int(min(box_y2, h))
        masks[idx, y_min:y_max, x_min:x_max] = 1.0
    padded_masks = torch.zeros((len(boxes), h_pad, w_pad), dtype=torch.float, device=device)
    padded_masks[:, :h, :w] = masks
    return padded_masks


def first_occurrences(values):
    unique, idx, counts = torch.unique(
        values,
        dim=0,
        sorted=True,
        return_inverse=True,
        return_counts=True
    )
    # restore original ordering of occurrences
    _, ind_sorted = torch.sort(idx, stable=True)
    cum_sum = counts.cumsum(0)
    start_idx = torch.cat((
        torch.tensor([0], device=cum_sum.device),
        cum_sum[:-1]
    ))
    return ind_sorted, start_idx, counts


class DiffusionModel(nn.Module):
    # Only the instance models pad to a multiple of the backbone stride
    size_divisibility = 0

    def __init__(self, cfg):
        super().__init__()

        self.backbone = build_backbone(cfg)
        self.encoder = build_encoder(cfg, input_shape=self.backbone.output_shape())
        self.decoder = build_decoder(cfg, input_shape=self.backbone.output_shape())

        self.mask_on = cfg.MODEL.MASK_ON
        self.num_classes = cfg.MODEL.DECODER.NUM_CLASSES

        self.register_buffer("pixel_mean", torch.tensor(cfg.MODEL.PIXEL_MEAN).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(cfg.MODEL.PIXEL_STD).view(-1, 1, 1), False)

    @property
    def device(self):
        return self.pixel_mean.device

    def _move_to_current_device(self, x):
        return move_device_like(x, self.pixel_mean)

    def preprocess_image(self, batched_inputs):
        # Normalize, pad and batch the input images.
        images = [self._move_to_current_device(x["image"]) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(
            images,
            self.size_divisibility,
        )
        return images

    def box_postprocess(self, out_bbox, img_h, img_w):
        # postprocess box height and width
        boxes = box_cxcywh_to_xyxy(out_bbox)
        scale_fct = torch.tensor([img_w, img_h, img_w, img_h])
        scale_fct = scale_fct.to(out_bbox)
        boxes = boxes * scale_fct
        return boxes

    def encode(self, batched_inputs):
        images = self.preprocess_image(batched_inputs)
        features = self.backbone(images.tensor)
        mask_features, transformer_encoder_features, multi_scale_features = self.encoder(features)
        return images, mask_features, multi_scale_features

    def decode(self, multi_scale_features, mask_features, *args, **kwargs):
        return self.decoder([multi_scale_features, mask_features, None], *args, **kwargs)

    def move_gt(self, batched_inputs, key):
        return [x[key].to(self.device) for x in batched_inputs]

    def rescale_sizes(self, images, input_per_image, image_size):
        height = input_per_image.get("height", image_size[0])
        width = input_per_image.get("width", image_size[1])

        new_size = (images.tensor.shape[-2], images.tensor.shape[-1])  # padded size (divisible to 32)

        box_height = new_size[0]/image_size[0]*height
        box_width = new_size[1]/image_size[1]*width
        return height, width, box_height, box_width

    def base_target(self, targets_per_image):
        h, w = targets_per_image.image_size
        image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=self.device)

        gt_classes = targets_per_image.gt_classes.long()
        gt_boxes = targets_per_image.gt_boxes.tensor / image_size_xyxy
        gt_boxes_xywh = box_xyxy_to_cxcywh(gt_boxes)
        return {"labels": gt_classes, "boxes_xyxy": gt_boxes, "boxes_xywh": gt_boxes_xywh, "image_size": image_size_xyxy}


class InstanceDiffusionModel(DiffusionModel):
    def __init__(self, cfg):
        super().__init__(cfg)

        size_divisibility = cfg.MODEL.BACKBONE.SIZE_DIVISIBILITY
        if size_divisibility < 0:
            # use backbone size_divisibility if not set
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility

    def postprocess(self, batched_inputs, images, box_results, cls_results, *extra_results):
        processed_results = []

        for box_result_per_image, cls_result_per_image, *extra_per_image, input_per_image, image_size in zip(
            box_results, cls_results, *extra_results, batched_inputs, images.image_sizes
        ):  # image_size is augmented size, not divisible to 32
            height, width, box_height, box_width = self.rescale_sizes(images, input_per_image, image_size)
            box_result_per_image = self.box_postprocess(box_result_per_image, box_height, box_width)

            instance_r = retry_if_cuda_oom(self.instance_inference)(cls_result_per_image, *extra_per_image, box_result_per_image, (images.tensor.shape[-2], images.tensor.shape[-1]), (height, width), image_size)
            processed_results.append({"instances": instance_r})
        return processed_results

    def select_topk(self, scores, topk):
        num_queries = scores.shape[0]
        labels = torch.arange(self.num_classes, device=self.device).unsqueeze(0).repeat(num_queries, 1).flatten(0, 1)
        scores_per_image, topk_indices = scores.flatten(0, 1).topk(min(topk, scores.numel()), sorted=False)
        labels_per_image = labels[topk_indices]
        return scores_per_image, labels_per_image, topk_indices // self.num_classes


@META_ARCH_REGISTRY.register()
class DetectionDiffusionModel(InstanceDiffusionModel):
    def forward(self, batched_inputs):
        images, mask_features, multi_scale_features = self.encode(batched_inputs)

        if self.training:
            targets = self.prepare_targets(self.move_gt(batched_inputs, "instances"), images)
            loss_dict = self.decode(multi_scale_features, mask_features, targets)
            return loss_dict
        else:
            box_results, cls_results = self.decode(multi_scale_features, mask_features, image_sizes=images.image_sizes)
            return self.postprocess(batched_inputs, images, box_results, cls_results)

    def instance_inference(self, mask_cls, mask_box_result, tensor_size, original_image_size, new_image_size):
        scores = mask_cls.sigmoid()  # [100, 80]

        scores_per_image, labels_per_image, topk_indices = self.select_topk(scores, 300)  # select 300
        mask_box_result = mask_box_result[topk_indices]

        result = Instances(original_image_size)
        result.pred_boxes = Boxes(mask_box_result)
        result.scores = scores_per_image
        result.pred_classes = labels_per_image

        return result

    def prepare_targets(self, targets, images):
        new_targets = []
        h_pad, w_pad = images.tensor.shape[-2:]
        for targets_per_image in targets:
            h, w = targets_per_image.image_size
            new_target = self.base_target(targets_per_image)
            new_target["bitmasks"] = box_masks(targets_per_image.gt_boxes.tensor, h, w, h_pad, w_pad, self.device)
            new_targets.append(new_target)
        return new_targets


@META_ARCH_REGISTRY.register()
class SegmentationDiffusionModel(InstanceDiffusionModel):
    def __init__(self, cfg):
        super().__init__(cfg)

        self.mask_target_size = cfg.MODEL.DECODER.MASK_TARGET_SIZE

    def forward(self, batched_inputs):
        images, mask_features, multi_scale_features = self.encode(batched_inputs)

        if self.training:
            targets = self.prepare_targets(self.move_gt(batched_inputs, "instances"), images, mask_size=mask_features.shape[-2:])
            loss_dict = self.decode(multi_scale_features, mask_features, targets)
            return loss_dict
        else:
            box_results, cls_results, mask_results = self.decode(multi_scale_features, mask_features, image_sizes=images.image_sizes)
            return self.postprocess(batched_inputs, images, box_results, cls_results, mask_results)

    def instance_inference(self, mask_cls, mask_pred, mask_box_result, tensor_size, original_image_size, new_image_size):
        scores = mask_cls.sigmoid()  # [100, 80]

        scores_per_image, labels_per_image, topk_indices = self.select_topk(scores, 100)  # select 100
        mask_pred = mask_pred[topk_indices]
        mask_box_result = mask_box_result[topk_indices]

        mask_pred = F.interpolate(
            mask_pred.unsqueeze(0),
            size=tensor_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        mask_pred = retry_if_cuda_oom(sem_seg_postprocess)(
            mask_pred, new_image_size, original_image_size[0], original_image_size[1]
        )

        image_size = mask_pred.shape[-2:]
        result = Instances(image_size)
        # mask (before sigmoid)
        result.pred_masks = (mask_pred > 0).float()
        # half mask box half pred box
        result.pred_boxes = Boxes(mask_box_result)
        # Uncomment the following to get boxes from masks (this is slow)
        # result.pred_boxes = BitMasks(mask_pred > 0).get_bounding_boxes()

        # calculate average mask prob
        mask_scores_per_image = (mask_pred.sigmoid().flatten(1) * result.pred_masks.flatten(1)).sum(1) / (result.pred_masks.flatten(1).sum(1) + 1e-6)
        result.scores = scores_per_image * mask_scores_per_image
        result.pred_classes = labels_per_image
        return result

    def prepare_targets(self, targets, images, mask_size=None):
        new_targets = []
        h_pad, w_pad = images.tensor.shape[-2:]
        for targets_per_image in targets:
            new_target = self.base_target(targets_per_image)
            new_targets.append(new_target)

            if self.mask_on and hasattr(targets_per_image, "gt_masks") and hasattr(targets_per_image, "gt_bitmask"):
                gt_masks = targets_per_image.gt_bitmask.float()
                padded_masks = torch.zeros((gt_masks.shape[0], h_pad, w_pad), dtype=gt_masks.dtype, device=gt_masks.device)
                padded_masks[:, : gt_masks.shape[1], : gt_masks.shape[2]] = gt_masks
                new_target.update({"masks": targets_per_image.gt_masks, "bitmasks": padded_masks})
                if mask_size is not None:
                    if len(gt_masks) > 0:
                        padded_masks_interpolated = F.interpolate(
                            padded_masks.unsqueeze(0),
                            size=mask_size,
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)
                    else:
                        padded_masks_interpolated = torch.zeros((gt_masks.shape[0], mask_size[0], mask_size[1]), device=gt_masks.device).float()
                    new_target["bitmasks_interpolated"] = padded_masks_interpolated
        return new_targets


@META_ARCH_REGISTRY.register()
class SceneGraphDiffusion(DiffusionModel):
    def __init__(self, cfg):
        super().__init__(cfg)

        self.num_samples = cfg.MODEL.DIFFUSION.NUM_SAMPLES
        self.nms_thresh = cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST
        self.num_relation_classes = cfg.MODEL.DECODER.NUM_RELATION_CLASSES

        self.undersample_param = cfg.DATASETS.VISUAL_GENOME.UNDERSAMPLE_PARAM
        self.oversample_param = cfg.DATASETS.VISUAL_GENOME.OVERSAMPLE_PARAM
        self.statistics = MetadataCatalog.get(cfg.DATASETS.TRAIN[0]).statistics
        empty_rel_weight = self.statistics['fg_rel_count'] / self.statistics['fg_rel_count'].sum()
        empty_rel_weight = torch.maximum((self.oversample_param / (empty_rel_weight + 1e-5)).sqrt(), torch.ones_like(empty_rel_weight))
        empty_rel_weight = torch.pow(empty_rel_weight, self.undersample_param)
        empty_rel_weight[-1] = 0.1
        self.register_buffer("empty_rel_weight", empty_rel_weight, False)

    def forward(self, batched_inputs):
        images, mask_features, multi_scale_features = self.encode(batched_inputs)
        if self.training:
            gt_instances = self.move_gt(batched_inputs, "instances")
            gt_relations = self.move_gt(batched_inputs, "relations")
            targets = self.prepare_targets((gt_instances, gt_relations), images)
            loss_dict = self.decode(multi_scale_features, mask_features, targets)
            return loss_dict
        else:
            num_samples = self.num_samples
            sample_results = [self.decode(multi_scale_features, mask_features, image_sizes=images.image_sizes) for sample_idx in range(num_samples)]
            subject_box_results, subject_label_results, object_box_results, object_label_results, relation_label_results = (
                torch.cat([sample_result[i] for sample_result in sample_results], dim=1) for i in range(5)
            )

            results = []
            for subject_box_result_per_image, subject_cls_result_per_image, object_box_result_per_image, object_cls_result_per_image, relation_cls_result_per_image, input_per_image, image_size in zip(
                subject_box_results, subject_label_results, object_box_results, object_label_results, relation_label_results, batched_inputs, images.image_sizes
            ):  # image_size is augmented size, not divisible to 32
                height, width, box_height, box_width = self.rescale_sizes(images, input_per_image, image_size)
                subject_box_result_per_image = self.box_postprocess(subject_box_result_per_image, box_height, box_width)
                object_box_result_per_image = self.box_postprocess(object_box_result_per_image, box_height, box_width)
                result = self.inference({"relation_logits": relation_cls_result_per_image, "relation_subject_logits": subject_cls_result_per_image, "relation_object_logits": object_cls_result_per_image, "relation_subject_boxes": subject_box_result_per_image, "relation_object_boxes": object_box_result_per_image}, (height, width))
                results.append({"instances": result, "rel_pair_idxs": result._rel_pair_idxs, "pred_rel_scores": result._pred_rel_scores, "pred_rel_labels": result._pred_rel_labels, "query_index": result._query_index, "triplet_scores": result._triplet_scores})
            return results

    def get_center_coords(self, boxes):
        x0, y0, x1, y1 = boxes.unbind(-1)
        b = [(x0 + x1) / 2, (y0 + y1) / 2]
        return torch.stack(b, dim=-1)

    def get_box_from_center_coords(self, center_coords1, center_coords2):
        x_min = torch.min(center_coords1[:, 0], center_coords2[:, 0])
        y_min = torch.min(center_coords1[:, 1], center_coords2[:, 1])
        x_max = torch.max(center_coords1[:, 0], center_coords2[:, 0])
        y_max = torch.max(center_coords1[:, 1], center_coords2[:, 1])

        return torch.stack([x_min, y_min, x_max, y_max], dim=-1)

    def prepare_targets(self, targets, images):
        new_targets = []
        h_pad, w_pad = images.tensor.shape[-2:]
        for targets_per_image, relations_per_image in zip(targets[0], targets[1]):
            h, w = targets_per_image.image_size
            new_target = self.base_target(targets_per_image)
            image_size_xyxy = new_target["image_size"]

            # Generate masks for each relation triplet
            subject_boxes = targets_per_image.gt_boxes[relations_per_image[:, 0]].tensor
            object_boxes = targets_per_image.gt_boxes[relations_per_image[:, 1]].tensor
            subject_boxes_center = self.get_center_coords(subject_boxes)
            object_boxes_center = self.get_center_coords(object_boxes)
            relation_boxes = self.get_box_from_center_coords(subject_boxes_center, object_boxes_center)
            relation_boxes_xywh = box_xyxy_to_cxcywh(relation_boxes / image_size_xyxy)

            # The predicate mask stays at least one pixel wide and tall when the two centres line up
            predicate_boxes = relation_boxes.clone()
            predicate_boxes[:, 2:] = torch.maximum(predicate_boxes[:, 2:], predicate_boxes[:, :2] + 1)

            new_target.update({
                "relations": relations_per_image,
                "subject_bitmasks": box_masks(subject_boxes, h, w, h_pad, w_pad, self.device),
                "object_bitmasks": box_masks(object_boxes, h, w, h_pad, w_pad, self.device),
                "predicate_bitmasks": box_masks(predicate_boxes, h, w, h_pad, w_pad, self.device),
                "relation_boxes_xywh": relation_boxes_xywh,
            })
            new_targets.append(new_target)
        return new_targets

    # For each box, return the index (0..K-1) of the kept box that suppresses it.
    # If a box is kept, it maps to its own position in `keep`.
    #
    # Returns:
    #     assignment: Tensor [N] with values in [0, K-1]
    def invert_batched_nms(
        self, image_boxes, image_scores, image_pred_classes, keep, nms_thresh
    ):
        N = image_boxes.tensor.shape[0]
        K = keep.shape[0]
        device = image_boxes.device

        if N == 0:
            return torch.empty(0, dtype=torch.long, device=device)

        # IoU between all boxes and kept boxes
        ious = pairwise_iou(image_boxes, image_boxes[keep])  # [N, K]

        keep_scores = image_scores[keep]  # [K]

        # Expand for broadcasting
        scores = image_scores.unsqueeze(1)              # [N, 1]
        keep_scores_exp = keep_scores.unsqueeze(0)      # [1, K]

        classes = image_pred_classes.unsqueeze(1)             # [N, 1]
        keep_classes = image_pred_classes[keep].unsqueeze(0)  # [1, K]

        # Valid suppression candidates
        valid = (
            (classes == keep_classes) &
            (keep_scores_exp >= scores) &
            (ious > nms_thresh)
        )  # [N, K]

        # Positions inside `keep`
        keep_positions = torch.arange(K, device=device).unsqueeze(0).expand(N, K)

        # Mask invalid with sentinel K
        masked_positions = torch.where(valid, keep_positions, torch.full_like(keep_positions, K))

        # First valid suppressor in NMS order
        best_keep_pos = masked_positions.argmin(dim=1)  # [N]

        has_match = valid.any(dim=1)

        assignment = torch.empty(N, dtype=torch.long, device=device)

        # Suppressed boxes → index in keep
        assignment[has_match] = best_keep_pos[has_match]

        # Kept boxes → map to their own position in keep
        inverse_keep = torch.full((N,), -1, dtype=torch.long, device=device)
        inverse_keep[keep] = torch.arange(K, device=device)
        is_kept = inverse_keep >= 0
        assignment[is_kept] = inverse_keep[is_kept]

        # A rounding difference in the IoU can leave a suppressed box without a match, use the closest kept box of its class
        unmatched = ~has_match & ~is_kept
        closest_keep_pos = torch.where(classes == keep_classes, ious, torch.full_like(ious, -1.0)).argmax(dim=1)
        assignment[unmatched] = closest_keep_pos[unmatched]

        return assignment

    def detect_objects(self, subj_probs, obj_probs, box_per_image_s, box_per_image_o, score_thresh):
        image_probs = torch.cat([subj_probs, obj_probs], dim=0)
        image_probs_mask = image_probs > score_thresh
        image_probs_indices = image_probs_mask.nonzero(as_tuple=True)
        image_boxes_all = Boxes(torch.cat([box_per_image_s, box_per_image_o]))
        image_boxes = image_boxes_all[image_probs_indices[0]]
        image_scores = image_probs[image_probs_mask]
        image_pred_classes = image_probs_indices[1]
        keep = batched_nms(
            image_boxes.tensor,
            image_scores,
            image_pred_classes,
            self.nms_thresh
        )

        iou_assignments = self.invert_batched_nms(image_boxes, image_scores, image_pred_classes, keep, self.nms_thresh)

        sub_iou_assignment = torch.zeros_like(subj_probs, dtype=torch.long) - 1
        obj_iou_assignment = torch.zeros_like(obj_probs, dtype=torch.long) - 1
        subject_mask = image_probs_indices[0] < subj_probs.shape[0]
        sub_iou_assignment[image_probs_indices[0][subject_mask], image_probs_indices[1][subject_mask]] = iou_assignments[subject_mask]
        obj_iou_assignment[image_probs_indices[0][~subject_mask] - subj_probs.shape[0], image_probs_indices[1][~subject_mask]] = iou_assignments[~subject_mask]

        return image_boxes[keep], image_scores[keep], image_pred_classes[keep], sub_iou_assignment, obj_iou_assignment

    def select_triplets(self, triplets, k):
        # Remove duplicate triplets
        ind_sorted, start_idx, counts = first_occurrences(triplets)
        keep_triplet = torch.zeros_like(triplets[:, 0])
        first_indices = ind_sorted[start_idx]
        keep_triplet[first_indices] = 1
        keep_triplet_idx = (keep_triplet == 1).nonzero(as_tuple=False).squeeze(1)

        # Select up to k occurrences of each unique subject-object pair
        triplets_selected = triplets[keep_triplet_idx]
        ind_sorted, start_idx, counts = first_occurrences(triplets_selected[..., :2])
        keep_triplet_selected = torch.zeros_like(keep_triplet_idx)
        for i in range(k):
            occurrence_mask = counts > i
            occurrence_indices = ind_sorted[start_idx[occurrence_mask] + i]
            keep_triplet_selected[occurrence_indices] = 1
        return keep_triplet_idx[keep_triplet_selected == 1][:100]

    def set_relations(self, result, rel_pair_idxs, pred_rel_scores, pred_rel_labels, query_index, triplet_scores):
        result._rel_pair_idxs = rel_pair_idxs
        result._pred_rel_scores = pred_rel_scores
        result._pred_rel_labels = pred_rel_labels
        result._query_index = query_index
        result._triplet_scores = triplet_scores

    def inference(self, output, image_size):
        k = 3
        factor = 1.0
        lambda_scale = 0.4
        # ----------------------------
        # Convert logits -> probabilities
        # ----------------------------
        subj_probs = torch.sigmoid(output['relation_subject_logits'])  # [Q, Cs]
        obj_probs  = torch.sigmoid(output['relation_object_logits'])   # [Q, Co]
        rel_probs  = torch.sigmoid(output['relation_logits'] + lambda_scale * torch.log(self.empty_rel_weight[..., :-1]).unsqueeze(0))          # [Q, R]
        rel_probs_pad  = nn.functional.pad(rel_probs, (0, 1), value=0.)

        # ----------------------------
        # Get boxes
        # ----------------------------
        box_per_image_s = output['relation_subject_boxes']
        box_per_image_o = output['relation_object_boxes']

        device = subj_probs.device

        # ----------------------------
        # Hyperparams
        # ----------------------------
        score_thresh = 0.05

        # ----------------------------
        # BUILD RESULT INSTANCES
        # ----------------------------
        result = Instances(image_size)
        result.pred_boxes, result.scores, result.pred_classes, sub_iou_assignment, obj_iou_assignment = self.detect_objects(
            subj_probs, obj_probs, box_per_image_s, box_per_image_o, score_thresh
        )

        # Get top-k triplets
        valid_triplets = (subj_probs > score_thresh).unsqueeze(-1) & (obj_probs > score_thresh).unsqueeze(-2)
        valid_query_idx, valid_subj_idx, valid_obj_idx = valid_triplets.nonzero(as_tuple=True)
        subj_idx_mapped = sub_iou_assignment[valid_query_idx, valid_subj_idx]
        obj_idx_mapped = obj_iou_assignment[valid_query_idx, valid_obj_idx]
        pair_score = subj_probs[valid_query_idx, valid_subj_idx] * obj_probs[valid_query_idx, valid_obj_idx]
        rel_probs_valid = rel_probs[valid_query_idx]  # [num_valid_pairs, R]
        triplet_scores = pair_score[..., None] * (rel_probs_valid ** factor) # [num_valid_pairs, R]

        # triplet_scores = pair_score.unsqueeze(-1) * rel_probs[valid_query_idx]
        triplet_scores_flat = triplet_scores.flatten()
        num_triplets = len(triplet_scores_flat)
        topk_triplet_idx = triplet_scores_flat.topk(num_triplets).indices
        # Convert flat indices back to (pair_idx, rel_idx)
        pair_idx, rel_idx = torch.unravel_index(topk_triplet_idx, triplet_scores.shape)
        triplets = torch.stack([subj_idx_mapped[pair_idx], obj_idx_mapped[pair_idx], rel_idx], dim=-1)
        valid = triplets[..., 0] != triplets[..., 1]
        triplets = triplets[valid]

        if len(triplets) == 0:
            self.set_relations(
                result,
                torch.zeros((0, 2), dtype=torch.long, device=device),
                torch.zeros((0, rel_probs_pad.shape[-1]), device=device),
                torch.zeros((0,), dtype=torch.long, device=device),
                torch.zeros((0,), dtype=torch.long, device=device),
                torch.zeros((0,), device=device),
            )
            return result

        keep_triplet_idx = self.select_triplets(triplets, k)
        sorting_idx_range = torch.arange(
            len(keep_triplet_idx),
            device=triplets.device
        )
        self.set_relations(
            result,
            triplets[keep_triplet_idx][..., :2],
            rel_probs_pad[valid_query_idx][pair_idx][valid][keep_triplet_idx],
            rel_idx[valid][keep_triplet_idx],
            sorting_idx_range,
            triplet_scores_flat[topk_triplet_idx][valid][keep_triplet_idx],
        )

        return result