import copy
import logging
from collections import defaultdict

import numpy as np
import torch
from pycocotools import mask as coco_mask

from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.structures import BoxMode
from detectron2.utils.registry import Registry

DATASET_MAPPER_REGISTRY = Registry("DATASET_MAPPER")


def build_flip(cfg):
    if cfg.INPUT.RANDOM_FLIP == "none":
        return []
    return [
        T.RandomFlip(
            horizontal=cfg.INPUT.RANDOM_FLIP == "horizontal",
            vertical=cfg.INPUT.RANDOM_FLIP == "vertical",
        )
    ]


def build_transform_gen(cfg, is_train):
    if is_train:
        min_size = cfg.INPUT.MIN_SIZE_TRAIN
        max_size = cfg.INPUT.MAX_SIZE_TRAIN
        sample_style = cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING
    else:
        min_size = cfg.INPUT.MIN_SIZE_TEST
        max_size = cfg.INPUT.MAX_SIZE_TEST
        sample_style = "choice"
    augmentation = [T.ResizeShortestEdge(min_size, max_size, sample_style)]
    if is_train:
        augmentation += build_flip(cfg)
    return augmentation


def build_transform_gen_maskformer(cfg, is_train):
    assert is_train, "Only support training augmentation"
    image_size = cfg.INPUT.IMAGE_SIZE
    return build_flip(cfg) + [
        T.ResizeScale(
            min_scale=cfg.INPUT.MIN_SCALE,
            max_scale=cfg.INPUT.MAX_SCALE,
            target_height=image_size,
            target_width=image_size,
        ),
        T.FixedSizeCrop(crop_size=(image_size, image_size)),
    ]


def convert_coco_poly_to_mask(segmentations, height, width):
    masks = []
    for polygons in segmentations:
        rles = coco_mask.frPyObjects(polygons, height, width)
        mask = coco_mask.decode(rles)
        if len(mask.shape) < 3:
            mask = mask[..., None]
        masks.append(torch.as_tensor(mask, dtype=torch.uint8).any(dim=2))
    if masks:
        return torch.stack(masks, dim=0)
    return torch.zeros((0, height, width), dtype=torch.uint8)


def relations_to_tensor(relations, filter_duplicates):
    if filter_duplicates:
        relation_dict = defaultdict(list)
        for object_0, object_1, relation in relations:
            relation_dict[(object_0, object_1)].append(relation)
        relations = [(k[0], k[1], np.random.choice(v)) for k, v in relation_dict.items()]
    return torch.as_tensor(np.ascontiguousarray(relations))


def remap_relations(relations, filter_mask):
    if filter_mask.all():
        return relations if len(relations) > 0 else torch.zeros(0, 3).long()
    kept = torch.arange(filter_mask.size(0))[filter_mask]
    object_mapper = {int(old_idx): new_idx for new_idx, old_idx in enumerate(kept)}
    new_relations = [
        [object_mapper[object_0], object_mapper[object_1], relation]
        for object_0, object_1, relation in relations.numpy()
        if object_0 in object_mapper and object_1 in object_mapper
    ]
    if new_relations:
        return torch.tensor(new_relations)
    return torch.zeros(0, 3).long()


class BaseDatasetMapper:
    make_bitmask = True  # also make `gt_bitmask` from the polygons

    def __init__(self, cfg, is_train):
        self.mask_on = cfg.MODEL.MASK_ON
        self.img_format = cfg.INPUT.FORMAT
        self.is_train = is_train

    def _read_and_augment(self, dataset_dict):
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        # the real image size wins over the one in the dict
        dataset_dict["height"], dataset_dict["width"] = image.shape[:2]
        image, transforms = self._augment(image)
        # tensors are much cheaper than numpy arrays to pass between dataloader workers
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        return transforms, image.shape[:2]

    def _transform_annotations(self, dataset_dict, transforms, image_shape):
        for anno in dataset_dict["annotations"]:
            anno.pop("keypoints", None)
            if not self.mask_on:
                anno.pop("segmentation", None)

        annos = [
            utils.transform_instance_annotations(obj, transforms, image_shape)
            for obj in dataset_dict.pop("annotations")
            if obj.get("iscrowd", 0) == 0
        ]
        instances = utils.annotations_to_instances(annos, image_shape)

        # after cropping the boxes may no longer fit the objects tightly, so get them from the masks
        # (when no objects are left there are no masks, and nothing to fix)
        if self.recompute_boxes and annos:
            instances.gt_boxes = instances.gt_masks.get_bounding_boxes()
        instances, filter_mask = utils.filter_empty_instances(instances, return_mask=True)
        if self.make_bitmask and hasattr(instances, "gt_masks"):
            h, w = instances.image_size
            instances.gt_bitmask = convert_coco_poly_to_mask(instances.gt_masks.polygons, h, w)
        dataset_dict["instances"] = instances
        return filter_mask


@DATASET_MAPPER_REGISTRY.register()
class COCODatasetMapper(BaseDatasetMapper):
    def __init__(self, cfg, is_train=True):
        super().__init__(cfg, is_train)
        if cfg.INPUT.ENABLE_MASKFORMER_TRANSFORMS and is_train:
            self.tfm_gens = build_transform_gen_maskformer(cfg, is_train)
            self.recompute_boxes = self.mask_on
        else:
            self.tfm_gens = build_transform_gen(cfg, is_train)
            crop = cfg.INPUT.CROP.ENABLED and is_train
            if crop:
                self.tfm_gens.insert(0, T.RandomCrop(cfg.INPUT.CROP.TYPE, cfg.INPUT.CROP.SIZE))
            self.recompute_boxes = crop and self.mask_on
        self.augmentations = T.AugmentationList(self.tfm_gens)

        logging.getLogger(__name__).info(
            "Full TransformGens used in training: {}".format(str(self.tfm_gens))
        )

    def _augment(self, image):
        aug_input = T.AugInput(image, sem_seg=None)
        transforms = self.augmentations(aug_input)
        return aug_input.image, transforms

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)  # it is modified below
        transforms, image_shape = self._read_and_augment(dataset_dict)

        if not self.is_train:
            dataset_dict.pop("annotations", None)
            dataset_dict.pop("sem_seg_file_name", None)
            return dataset_dict

        if "annotations" in dataset_dict:
            self._transform_annotations(dataset_dict, transforms, image_shape)
        return dataset_dict


@DATASET_MAPPER_REGISTRY.register()
class SGDatasetMapper(BaseDatasetMapper):
    make_bitmask = False

    def __init__(self, cfg, is_train=True):
        super().__init__(cfg, is_train)
        if cfg.INPUT.CROP.ENABLED and is_train:
            self.crop_gen = [
                T.ResizeShortestEdge([400, 500, 600], sample_style="choice"),
                T.RandomCrop(cfg.INPUT.CROP.TYPE, cfg.INPUT.CROP.SIZE),
            ]
            self.recompute_boxes = self.mask_on
        else:
            self.crop_gen = None
            self.recompute_boxes = False
        self.tfm_gens = build_transform_gen(cfg, is_train)
        self.filter_duplicate_relations = cfg.DATASETS.VISUAL_GENOME.FILTER_DUPLICATE_RELATIONS

        logging.getLogger(__name__).info(
            "Full TransformGens used in training: {}, crop: {}".format(
                str(self.tfm_gens), str(self.crop_gen)
            )
        )

    def _augment(self, image):
        if self.crop_gen is None or np.random.rand() > 0.5:
            gens = self.tfm_gens
        else:
            gens = self.tfm_gens[:-1] + self.crop_gen + self.tfm_gens[-1:]
        return T.apply_transform_gens(gens, image)

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        transforms, image_shape = self._read_and_augment(dataset_dict)

        rel_present = "relations" in dataset_dict
        if rel_present:
            dataset_dict["relations"] = relations_to_tensor(
                dataset_dict["relations"], self.filter_duplicate_relations and self.is_train
            )

        if "annotations" in dataset_dict:
            filter_mask = self._transform_annotations(dataset_dict, transforms, image_shape)
            if rel_present:
                dataset_dict["relations"] = remap_relations(dataset_dict["relations"], filter_mask)
            else:
                dataset_dict["relations"] = torch.zeros(0, 3).long()
        return dataset_dict


@DATASET_MAPPER_REGISTRY.register()
class SGDatasetMapperM2F(COCODatasetMapper):
    def __init__(self, cfg, is_train=True):
        super().__init__(cfg, is_train)
        self.filter_duplicate_relations = cfg.DATASETS.VISUAL_GENOME.FILTER_DUPLICATE_RELATIONS

    def _add_original(self, dataset_dict, dataset_dict_original):
        annos = []
        # work on a copy, the data loader may hand out the same dict again
        for anno in copy.deepcopy(dataset_dict_original["annotations"]):
            anno["bbox"] = BoxMode.convert(anno["bbox"], anno["bbox_mode"], BoxMode.XYXY_ABS)
            anno["bbox_mode"] = BoxMode.XYXY_ABS
            if anno.get("iscrowd", 0) == 0:
                annos.append(anno)
        image_size = (dataset_dict["height"], dataset_dict["width"])
        dataset_dict["instances_original"] = utils.annotations_to_instances(annos, image_size)
        dataset_dict["relations_original"] = copy.deepcopy(dataset_dict["relations"])

    def __call__(self, dataset_dict_original):
        dataset_dict = copy.deepcopy(dataset_dict_original)  # it is modified below
        transforms, image_shape = self._read_and_augment(dataset_dict)

        rel_present = "relations" in dataset_dict
        if rel_present:
            dataset_dict["relations"] = relations_to_tensor(
                dataset_dict["relations"], self.filter_duplicate_relations and self.is_train
            )
        elif not self.is_train:
            dataset_dict.pop("annotations", None)
            dataset_dict.pop("sem_seg_file_name", None)
            return dataset_dict

        if "annotations" in dataset_dict:
            filter_mask = self._transform_annotations(dataset_dict, transforms, image_shape)
            if rel_present:
                if not self.is_train:
                    self._add_original(dataset_dict, dataset_dict_original)
                dataset_dict["relations"] = remap_relations(dataset_dict["relations"], filter_mask)
        return dataset_dict
