import json
import os
import pickle

import h5py
import numpy as np
import torch

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import Boxes, BoxMode, pairwise_iou


def sorted_by_index(name_to_idx):
    return sorted(name_to_idx, key=name_to_idx.get)


def load_ids_to_remove(path):
    try:
        with open(path, 'r') as f:
            ids = f.readlines()
        return {int(x.strip()) for x in ids[0].replace('[', '').replace(']', '').split(",")}
    except Exception:
        return set()


def remap_relations(relations, kept, num_objects):
    # Drop the relations that point to a removed object, renumber the others to the kept objects
    new_index = np.full(num_objects, -1)
    new_index[kept] = np.arange(len(kept))
    pairs = new_index[relations[:, :2]]
    valid = (pairs >= 0).all(axis=1)
    return np.column_stack((pairs[valid], relations[valid, 2])).astype(relations.dtype)


class VisualGenomeTrainData:
    def __init__(self, cfg, split='train'):
        self.cfg = cfg
        self.vg_cfg = cfg.DATASETS.VISUAL_GENOME
        self.split = split
        if split == 'train':
            self.mask_location = self.vg_cfg.TRAIN_MASKS
        elif split == 'val':
            self.mask_location = self.vg_cfg.VAL_MASKS
        else:
            self.mask_location = self.vg_cfg.TEST_MASKS
        self.mask_exists = os.path.isfile(self.mask_location)
        self.clamped = "clamped" in self.mask_location
        self.clipped = self.vg_cfg.CLIPPED
        self.precompute = not (self.vg_cfg.FILTER_EMPTY_RELATIONS or self.vg_cfg.FILTER_NON_OVERLAP)
        self.ids_to_remove = load_ids_to_remove('./data/datasets/images_to_remove.txt')

        self.dataset_dicts = self._fetch_data_dict()
        self.register_dataset()
        self.get_statistics()

    @property
    def dataset_name(self):
        return 'VG_{}'.format(self.split)

    def register_dataset(self):
        DatasetCatalog.register(self.dataset_name, lambda: self.dataset_dicts)

        # Get labels
        with open(self.vg_cfg.MAPPING_DICTIONARY, 'r') as f:
            self.mapping_dictionary = json.load(f)
        self.idx_to_classes = sorted_by_index(self.mapping_dictionary['label_to_idx'])
        self.idx_to_predicates = sorted_by_index(self.mapping_dictionary['predicate_to_idx'])
        self.idx_to_attributes = sorted_by_index(self.mapping_dictionary['attribute_to_idx'])
        MetadataCatalog.get(self.dataset_name).set(
            thing_classes=self.idx_to_classes,
            predicate_classes=self.idx_to_predicates,
            attribute_classes=self.idx_to_attributes,
        )

    def _fetch_data_dict(self):
        suffix = "".join([
            'masks' if self.mask_exists else '',
            '_oi' if 'oi' in self.mask_location else '',
            '_clamped' if self.clamped else '',
            '_precomp' if self.precompute else '',
            '_clipped' if self.clipped else '',
            '_overlapfalse' if not self.vg_cfg.FILTER_NON_OVERLAP else '',
            '_emptyfalse' if not self.vg_cfg.FILTER_EMPTY_RELATIONS else '',
            '_box{}'.format(self.vg_cfg.BOX_SCALE),
            '_val{}'.format(self.vg_cfg.NUMBER_OF_VALIDATION_IMAGES),
        ])
        file_name = "tmp/visual_genome_{}_data_{}.pkl".format(self.split, suffix)
        print("Loading file: ", file_name)
        if os.path.isfile(file_name):
            # If the data has been processed earlier, load that to save time
            with open(file_name, 'rb') as f:
                dataset_dicts = pickle.load(f)
        else:
            os.makedirs('tmp', exist_ok=True)
            dataset_dicts = self._process_data()
            with open(file_name, 'wb') as f:
                pickle.dump(dataset_dicts, f)
        return dataset_dicts

    def _process_data(self):
        # Remove corrupted images
        with open(self.vg_cfg.IMAGE_DATA, 'r') as f:
            image_data = json.load(f)
        self.corrupted_ims = ['1592', '1722', '4616', '4617']
        self.image_data = [img for img in image_data if str(img['image_id']) not in self.corrupted_ims]
        assert len(self.image_data) == 108073

        self.masks = None
        if self.mask_location != "":
            try:
                with open(self.mask_location, 'rb') as f:
                    self.masks = pickle.load(f)
            except Exception:
                pass  # Go on without masks
        with h5py.File(self.vg_cfg.VG_ATTRIBUTE_H5, 'r') as h5:
            return self._load_graphs(h5)

    def get_statistics(self, eps=1e-3, bbox_overlap=True):
        num_object_classes = len(MetadataCatalog.get(self.dataset_name).thing_classes) + 1
        num_relation_classes = len(MetadataCatalog.get(self.dataset_name).predicate_classes) + 1

        fg_matrix = np.zeros((num_object_classes, num_object_classes, num_relation_classes), dtype=np.int64)
        bg_matrix = np.zeros((num_object_classes, num_object_classes), dtype=np.int64)
        fg_rel_count = np.zeros((num_relation_classes), dtype=np.int64)
        for data in self.dataset_dicts:
            gt_relations = data['relations']
            gt_classes = np.array([x['category_id'] for x in data['annotations']])
            gt_boxes = np.array([x['bbox'] for x in data['annotations']])
            for (o1, o2), rel in zip(gt_classes[gt_relations[:, :2]], gt_relations[:, 2]):
                fg_matrix[o1, o2, rel] += 1
                fg_rel_count[rel] += 1

            for (o1, o2) in gt_classes[np.array(box_filter(gt_boxes, must_overlap=bbox_overlap), dtype=int)]:
                bg_matrix[o1, o2] += 1
        bg_matrix += 1
        fg_matrix[:, :, -1] = bg_matrix
        pred_dist = np.log(fg_matrix / fg_matrix.sum(2)[:, :, None] + eps)

        result = {
            'fg_matrix': torch.from_numpy(fg_matrix),
            'pred_dist': torch.from_numpy(pred_dist).float(),
            'fg_rel_count': torch.from_numpy(fg_rel_count).float(),
            'obj_classes': self.idx_to_classes + ['__background__'],
            'rel_classes': self.idx_to_predicates + ['__background__'],
            'att_classes': self.idx_to_attributes,
        }
        print(result['fg_rel_count'])
        MetadataCatalog.get(self.dataset_name).set(statistics=result)
        return result

    def _select_images(self, h5):
        data_split = h5['split'][:]
        split_flag = 2 if self.split == 'test' else 0
        split_mask = data_split == split_flag

        # Filter images without bounding boxes
        split_mask &= h5['img_to_first_box'][:] >= 0
        if self.vg_cfg.FILTER_EMPTY_RELATIONS:
            split_mask &= h5['img_to_first_rel'][:] >= 0
        image_index = np.where(split_mask)[0]

        if self.split == 'val':
            image_index = image_index[:self.vg_cfg.NUMBER_OF_VALIDATION_IMAGES]
        elif self.split == 'train':
            image_index = image_index[self.vg_cfg.NUMBER_OF_VALIDATION_IMAGES:]

        split_mask = np.zeros_like(data_split).astype(bool)
        split_mask[image_index] = True
        return split_mask, image_index

    def _make_objects(self, boxes, gt_classes, gt_attributes, gt_masks, height, width):
        objects = []
        kept = []
        mask_idx = 0
        for obj_idx in range(len(boxes)):
            resized_box = boxes[obj_idx] / self.vg_cfg.BOX_SCALE * max(height, width)
            obj = {
                "bbox": resized_box.tolist(),
                "bbox_mode": BoxMode.XYXY_ABS,
                "category_id": gt_classes[obj_idx] - 1,
                "attribute": gt_attributes[obj_idx],
            }
            if gt_masks is not None:
                if gt_masks['empty_index'][obj_idx]:
                    # Keep the polygons with at least 3 points
                    obj["segmentation"] = [poly for poly in gt_masks['polygons'][mask_idx] if len(poly) >= 6]
                    mask_idx += 1
                else:
                    obj["segmentation"] = []
                if len(obj["segmentation"]) == 0:
                    continue
            objects.append(obj)
            kept.append(obj_idx)
        return objects, kept

    def _load_graphs(self, h5):
        vg_cfg = self.vg_cfg
        split_mask, image_index = self._select_images(h5)

        # Get box information
        all_labels = h5['labels'][:, 0]
        all_attributes = h5['attributes'][:, :]
        all_boxes = h5['boxes_{}'.format(vg_cfg.BOX_SCALE)][:]  # cx, cy, w, h
        assert np.all(all_boxes[:, :2] >= 0)  # Sanity check
        assert np.all(all_boxes[:, 2:] > 0)  # No empty box

        # Convert from xc, yc, w, h to x1, y1, x2, y2
        all_boxes[:, :2] = all_boxes[:, :2] - all_boxes[:, 2:] / 2
        all_boxes[:, 2:] = all_boxes[:, :2] + all_boxes[:, 2:]

        first_box_index = h5['img_to_first_box'][split_mask]
        last_box_index = h5['img_to_last_box'][split_mask]
        first_relation_index = h5['img_to_first_rel'][split_mask]
        last_relation_index = h5['img_to_last_rel'][split_mask]

        # Load relation labels
        all_relations = h5['relationships'][:]
        all_relation_predicates = h5['predicates'][:, 0]

        image_indexer = np.arange(len(self.image_data))[split_mask]
        dataset_dicts = []
        num_rels = []
        num_objs = []
        for idx in range(len(image_index)):
            image_data = self.image_data[image_indexer[idx]]
            if self.clipped and image_data['coco_id'] in self.ids_to_remove:
                continue
            image_id = image_data['image_id']

            # Get masks if possible
            gt_masks = None
            if self.masks is not None:
                try:
                    gt_masks = self.masks[image_id]
                except KeyError:
                    print(image_id)  # No masks for this image, skip it
                    continue

            # Get annotations
            first_box, last_box = first_box_index[idx], last_box_index[idx]
            boxes = all_boxes[first_box:last_box + 1, :]
            gt_classes = all_labels[first_box:last_box + 1]
            gt_attributes = all_attributes[first_box:last_box + 1, :]

            first_rel, last_rel = first_relation_index[idx], last_relation_index[idx]
            if first_rel > -1:
                object_pairs = all_relations[first_rel:last_rel + 1] - first_box
                predicates = all_relation_predicates[first_rel:last_rel + 1] - 1
                relations = np.column_stack((object_pairs, predicates))
            else:
                assert not vg_cfg.FILTER_EMPTY_RELATIONS
                relations = np.zeros((0, 3), dtype=np.int32)

            # Objects without a usable mask are removed, so the relations have to follow
            objects, kept = self._make_objects(
                boxes, gt_classes, gt_attributes, gt_masks, image_data['height'], image_data['width']
            )
            if len(objects) == 0:
                continue  # Ignore the image
            relations = remap_relations(relations, kept, len(boxes))
            boxes = boxes[kept]
            if vg_cfg.FILTER_EMPTY_RELATIONS and len(relations) == 0:
                continue  # Ignore the image

            if vg_cfg.FILTER_NON_OVERLAP and self.split == 'train':
                # Remove the relations between boxes that don't overlap
                boxes_list = Boxes(boxes)
                ious = pairwise_iou(boxes_list, boxes_list)
                relation_boxes_ious = ious[relations[:, 0], relations[:, 1]]
                iou_indexes = np.where(relation_boxes_ious > 0.0)[0]
                if iou_indexes.size == 0:
                    continue  # Ignore the image
                relations = relations[iou_indexes]

            file_name = os.path.join(vg_cfg.IMAGES, '{}.jpg'.format(image_id))
            if not os.path.isfile(file_name):
                file_name = os.path.join(vg_cfg.IMAGES.replace('VG_100K', 'VG_100K_2'), '{}.jpg'.format(image_id))
            dataset_dicts.append({
                'file_name': file_name,
                'image_id': image_id,
                'height': image_data['height'],
                'width': image_data['width'],
                'relations': relations,
                'annotations': objects,
            })
            num_objs.append(len(objects))
            num_rels.append(len(relations))
        print("Max Rels:", np.max(num_rels), "Max Objs:", np.max(num_objs))
        print("Avg Rels:", np.mean(num_rels), "Avg Objs:", np.mean(num_objs))
        print("Median Rels:", np.median(num_rels), "Median Objs:", np.median(num_objs))
        return dataset_dicts


def box_filter(boxes, must_overlap=False):
    # Only include boxes that overlap as possible relations, if none overlap use all of them
    overlaps = bbox_overlaps(boxes.astype(float), boxes.astype(float), to_move=0) > 0
    np.fill_diagonal(overlaps, 0)

    if must_overlap:
        possible_boxes = np.column_stack(np.where(overlaps))
        if possible_boxes.size > 0:
            return possible_boxes

    all_possib = np.ones_like(overlaps, dtype=bool)
    np.fill_diagonal(all_possib, 0)
    return np.column_stack(np.where(all_possib))


def bbox_overlaps(boxes1, boxes2, to_move=1):
    # boxes1, boxes2: numpy, [num_obj, 4] (x1, y1, x2, y2)
    num_box1 = boxes1.shape[0]
    num_box2 = boxes2.shape[0]
    boxes1 = boxes1.reshape([num_box1, 1, -1])
    boxes2 = boxes2.reshape([1, num_box2, -1])
    lt = np.maximum(boxes1[:, :, :2], boxes2[:, :, :2])  # [N, M, 2]
    rb = np.minimum(boxes1[:, :, 2:], boxes2[:, :, 2:])  # [N, M, 2]

    wh = (rb - lt + to_move).clip(min=0)  # [N, M, 2]
    return wh[:, :, 0] * wh[:, :, 1]  # [N, M]
