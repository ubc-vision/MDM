import copy
import itertools
import logging
import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from functools import reduce

import numpy as np
import torch
from tqdm import tqdm

import detectron2.utils.comm as comm
from detectron2.data import MetadataCatalog
from detectron2.evaluation import COCOEvaluator
from detectron2.evaluation.evaluator import DatasetEvaluator
from detectron2.layers import paste_masks_in_image
from detectron2.structures import Instances
from detectron2.structures.boxes import Boxes, pairwise_iou
from detectron2.utils.memory import retry_if_cuda_oom
from detectron2.utils.registry import Registry
from fvcore.common.file_io import PathManager

from .utils import argsort_desc, intersect_2d

idx2predicate = {
    0: 'above', 1: 'across', 2: 'against', 3: 'along', 4: 'and',
    5: 'at', 6: 'attached to', 7: 'behind', 8: 'belonging to', 9: 'between',
    10: 'carrying', 11: 'covered in', 12: 'covering', 13: 'eating', 14: 'flying in',
    15: 'for', 16: 'from', 17: 'growing on', 18: 'hanging from', 19: 'has',
    20: 'holding', 21: 'in', 22: 'in front of', 23: 'laying on', 24: 'looking at',
    25: 'lying on', 26: 'made of', 27: 'mounted on', 28: 'near', 29: 'of',
    30: 'on', 31: 'on back of', 32: 'over', 33: 'painted on', 34: 'parked on',
    35: 'part of', 36: 'playing', 37: 'riding', 38: 'says', 39: 'sitting on',
    40: 'standing on', 41: 'to', 42: 'under', 43: 'using', 44: 'walking in',
    45: 'walking on', 46: 'watching', 47: 'wearing', 48: 'wears', 49: 'with',
}

SGMETRICS = ('SGRecall', 'SGNoGraphConstraintRecall', 'SGZeroShotRecall', 'SGPairAccuracy', 'SGMeanRecall',
             'query_count_per_rel_class', 'rel_class_info_per_query', 'recall_per_class')

RECALL_KS = (20, 50, 100)

SCENEGRAPH_METRIC_REGISTRY = Registry("SCENEGRAPH_METRIC_REGISTRY")


def _per_k(make_value):
    return {k: make_value() for k in RECALL_KS}


def _to_numpy(tensor):
    return tensor.detach().cpu().numpy()


def _union_of_matches(pred_to_gt, k):
    return reduce(np.union1d, pred_to_gt[:k])


def _add_pair_count(pair_counts, subj, obj, predicate, num_rel_category, count):
    key = f'{subj}_{obj}'
    if key not in pair_counts:
        pair_counts[key] = torch.zeros(num_rel_category)
    pair_counts[key][predicate] += count


def _match_predictions(global_container, local_container, mode):
    # Several metrics need the same matching, so it is computed once per image and kept in the local container
    if 'pred_to_gt' not in local_container:
        pred_rels = np.column_stack((local_container['pred_rel_inds'], local_container['rel_labels'])) #Backround index at the end
        pred_scores = local_container['rel_scores'][:, :-1].max(1) #Backround index at the end

        gt_triplets, gt_triplet_boxes, _ = _triplet(
            local_container['gt_rels'], local_container['gt_classes'], local_container['gt_boxes'])
        pred_triplets, pred_triplet_boxes, pred_triplet_scores = _triplet(
            pred_rels, local_container['pred_classes'], local_container['pred_boxes'], pred_scores,
            local_container['obj_scores'])

        # Compute recall. It's most efficient to match once and then do recall after
        pred_to_gt, index_list, recall_per_class_index = _compute_pred_matches(
            gt_triplets,
            pred_triplets,
            gt_triplet_boxes,
            pred_triplet_boxes,
            global_container['iou_thres'],
            phrdet=mode == 'phrdet',
        )
        local_container['gt_triplets'] = gt_triplets
        local_container['gt_triplet_boxes'] = gt_triplet_boxes
        local_container['pred_to_gt'] = pred_to_gt
        local_container['index_list'] = index_list
    return local_container['pred_to_gt'], local_container['index_list']


class SceneGraphEvaluator(DatasetEvaluator):

    def __init__(self, dataset_name, cfg, distributed, output_dir=None, metrics=None):
        self._mode = 'sgdet'
        self._distributed = distributed
        self._output_dir = output_dir
        self.cfg = cfg

        self._cpu_device = torch.device("cpu")
        self._logger = logging.getLogger('detectron2')

        if metrics is None:
            self._metrics = SGMETRICS
        else:
            for metric in metrics:
                assert metric in SGMETRICS, "Specified scene graph evaluation metric {} not suppoted. Currently supported metrics : {}".format(metric, SGMETRICS)
            self._metrics = metrics

        self._logger.info("Following metrics will be use for evaluation")
        self._logger.info("{}".format(self._metrics))

        self.detection_evaluator = COCOEvaluator(dataset_name, cfg, distributed, output_dir)
        self.detection_evaluator._tasks = ("bbox",)
        #Register a filed for each of the metric
        self._result_dict = {}
        self._evaluators = build_scenegraph_evaluators(self._metrics, cfg, self._result_dict, dataset_name)

        self._metadata = MetadataCatalog.get(dataset_name)

        self._ground_truths = []
        self._predictions = []
        self._total = 0
        self._zero_shot_triplets = self._get_zero_shot_triplets() - 1

    def reset(self, total):
        self.detection_evaluator.reset()
        self._ground_truths = []
        self._predictions = []
        self._total = total
        self._register_evaluator_containers(total)

    def _get_zero_shot_triplets(self):
        self._logger.info('Loading zero shot triplets')
        return torch.load(self.cfg.DATASETS.VISUAL_GENOME.ZERO_SHOT_TRIPLETS, map_location=torch.device("cpu")).long().numpy()

    def _mode_from_config(self, cfg):
        if cfg.MODEL.ROI_SCENEGRAPH_HEAD.USE_GT_BOX:
            if cfg.MODEL.ROI_SCENEGRAPH_HEAD.USE_GT_OBJECT_LABEL:
                return 'predcls'
            return 'sgcls'
        return 'sgdet'

    def _register_evaluator_containers(self, total):
        for evaluator in self._evaluators.values():
            evaluator.register_container(self._mode, self.cfg, total)

    def process(self, inputs, outputs):
        for idx, input in enumerate(inputs):
            height, width = outputs[idx]['instances'].image_size
            input['instances'], keep = _resize_instance_with_keep(input['instances'], height, width)
            input['relations'] = _remap_relations(input['relations'], keep)

        self.detection_evaluator.process(inputs, outputs)

        for input, output in zip(inputs, outputs):
            ground_truth = {
                'relation_tuple': input['relations'].to(self._cpu_device), #Relation tupe (obj_id, sub_id, relation label)
                'gt_boxes': input['instances'].gt_boxes.to(self._cpu_device), #Ground truth object boxes
                'labels': input['instances'].gt_classes.to(self._cpu_device), #Ground truth object classes
                'rel_pair_idxs': input['relations'][:, :2].to(self._cpu_device), #Realtion pair index (shape: (num of relations, 2))
            }

            prediction = {}
            if "instances" in output:
                prediction["image_id"] = input["image_id"]
                prediction["instances"] = output["instances"].to(self._cpu_device)
                for key in ('rel_pair_idxs', 'pred_rel_scores', 'pred_rel_labels', 'query_index'):
                    prediction[key] = output[key].to(self._cpu_device)

                for suffix in ('_1', '_3'):
                    if 'pred_rel_scores' + suffix in output:
                        for key in ('instances', 'rel_pair_idxs', 'pred_rel_scores'):
                            prediction[key + suffix] = output[key + suffix].to(self._cpu_device)

            ground_truth_cp = copy.deepcopy(ground_truth)
            prediction_cp = copy.deepcopy(prediction)
            self._ground_truths.append(ground_truth_cp)
            self._predictions.append(prediction_cp)

    def evaluate(self):
        #First evaluate the detection precisions
        result_detector = self.detection_evaluator.evaluate()

        if self._distributed:
            comm.synchronize()
            self._logger.info("Gathering data")
            predictions = comm.gather(self._predictions, dst=0)
            predictions = list(itertools.chain(*predictions))

            ground_truths = comm.gather(self._ground_truths, dst=0)
            ground_truths = list(itertools.chain(*ground_truths))

            if not comm.is_main_process():
                return {}
        else:
            predictions = self._predictions
            ground_truths = self._ground_truths

        self._logger.info("Predictions Gathered")

        if len(predictions) == 0:
            self._logger.warning("[SceneGraphEvaluator] Did not receive valid predictions.")
            return {}

        # The containers were sized by the caller, which can not know how many images were gathered
        if len(ground_truths) > self._total:
            self._register_evaluator_containers(len(ground_truths))

        if self._output_dir:
            with self._open_output("scenegraph_predictions.pth") as f:
                torch.save({'groundtruths': ground_truths, 'predictions': predictions}, f)
        self._logger.info("Saving output prediction")

        result_detector['SG'] = self._evaluate_scenegraphs(ground_truths, predictions)

        if self._output_dir:
            with self._open_output("result_dict.pth") as f:
                torch.save(self._result_dict, f)

        return result_detector

    def _open_output(self, file_name):
        PathManager.mkdirs(self._output_dir)
        return PathManager.open(os.path.join(self._output_dir, file_name), "wb")

    def _evaluate_scenegraphs(self, ground_truths, predictions):
        self._logger.info("Computing Scene Graph Metrics")
        num_rel_category = self.cfg.MODEL.DECODER.NUM_RELATION_CLASSES
        multiple_preds = self.cfg.TEST.RELATION.MULTIPLE_PREDS
        iou_thres = self.cfg.TEST.RELATION.IOU_THRESHOLD

        self._logger.info("Preparing Global Container")
        #Prepare Global container
        global_container = {
            'zeroshot_triplet': self._zero_shot_triplets,
            'result_dict': {},
            'mode': self._mode,
            'multiple_preds': multiple_preds,
            'num_rel_category': num_rel_category,
            'iou_thres': iou_thres,
        }

        for i, (groundtruth, prediction) in tqdm(enumerate(zip(ground_truths, predictions)), desc='Computing recalls'):
            self.evaluate_relation_of_one_image(groundtruth, prediction, global_container, i)

        self._logger.info("Scene Graph Metric Evaluation Complete. Computing recall statistics...")
        # ('SGRecall', 'SGNoGraphConstraintRecall', 'SGZeroShotRecall', 'SGPairAccuracy', 'SGMeanRecall')
        if 'SGMeanRecall' in self._evaluators:
            # calculate mean recall
            self._evaluators['SGMeanRecall'].calculate_mean_recall(self._mode)

        result_str = ''
        # print result
        for name in ('SGRecall', 'SGNoGraphConstraintRecall', 'SGZeroShotRecall', 'SGMeanRecall'):
            if name in self._evaluators:
                result_str += self._evaluators[name].generate_print_string(self._mode)

        if self.cfg.DATASETS.VISUAL_GENOME.USE_GT_BOX and self._mode != 'sgdet' and 'SGPairAccuracy' in self._evaluators:
            result_str += self._evaluators['SGPairAccuracy'].generate_print_string(self._mode)
        if 'recall_per_class' in self._evaluators:
            result_str += self._evaluators['recall_per_class'].generate_print_string(self._mode, self.cfg, len(ground_truths))
        result_str += '=' * 100 + '\n'

        self._logger.info('Scene Graph Results for mode: {}'.format(self._mode))
        print(result_str)
        ret = OrderedDict()
        if 'SGMeanRecall' in self._evaluators:
            for k, v in self._result_dict[self._mode + '_mean_recall'].items():
                ret['SGMeanRecall@{}'.format(k)] = float(v)
        if 'SGRecall' in self._evaluators:
            for k, v in self._result_dict[self._mode + '_recall'].items():
                ret['SGRecall@{}'.format(k)] = np.mean(v)
        return ret

    def evaluate_relation_of_one_image(self, groundtruth, prediction, global_container, i):
        #unpack all inputs
        mode = global_container['mode']

        local_container = {}
        local_container['gt_rels'] = _to_numpy(groundtruth['relation_tuple'].long())

        # if there is no gt relations for current image, then skip it
        if len(local_container['gt_rels']) == 0:
            return

        local_container['gt_boxes'] = _to_numpy(groundtruth['gt_boxes'].tensor) # (#gt_objs, 4)
        local_container['gt_classes'] = _to_numpy(groundtruth['labels'].long()) # (#gt_objs, )
        # about relations
        local_container['pred_rel_inds'] = _to_numpy(prediction['rel_pair_idxs'].long()) # (#pred_rels, 2)
        local_container['rel_scores'] = _to_numpy(prediction['pred_rel_scores']) # (#pred_rels, num_pred_class)
        local_container['rel_labels'] = _to_numpy(prediction['pred_rel_labels'])
        local_container['query_index'] = _to_numpy(prediction['query_index'])

        # about objects
        local_container['pred_boxes'] = _to_numpy(prediction['instances'].pred_boxes.tensor) # (#pred_objs, 4)
        local_container['pred_classes'] = _to_numpy(prediction['instances'].pred_classes.long()) # (#pred_objs, )
        local_container['obj_scores'] = _to_numpy(prediction['instances'].scores) # (#pred_objs, )

        # to calculate accuracy, only consider those gt pairs
        # This metric is used by "Graphical Contrastive Losses for Scene Graph Parsing"
        # for sgcls and predcls
        if mode != 'sgdet' and 'SGPairAccuracy' in self._metrics:
            self._evaluators['SGPairAccuracy'].prepare_gtpair(local_container)

        # to calculate the prior label based on statistics
        if 'SGZeroShotRecall' in self._metrics:
            self._evaluators['SGZeroShotRecall'].prepare_zeroshot(global_container, local_container)

        if mode == 'predcls':
            local_container['pred_boxes'] = local_container['gt_boxes']
            local_container['pred_classes'] = local_container['gt_classes']
            local_container['obj_scores'] = np.ones(local_container['gt_classes'].shape[0])

        elif mode == 'sgcls':
            if local_container['gt_boxes'].shape[0] != local_container['pred_boxes'].shape[0]:
                print('Num of GT boxes is not matching with num of pred boxes in SGCLS')
        elif mode == 'sgdet' or mode == 'phrdet':
            pass
        else:
            raise ValueError('invalid mode')

        if local_container['pred_rel_inds'].shape[0] == 0:
            return

        # NOTE: the matching must be run first (several important variables need to be update)
        _match_predictions(global_container, local_container, mode)

        # Traditional Metric with Graph Constraint
        if 'SGRecall' in self._metrics:
            self._evaluators['SGRecall'].calculate_recall(global_container, local_container, mode)

        if 'query_count_per_rel_class' in self._metrics:
            self._evaluators['query_count_per_rel_class'].calculate(global_container, local_container, mode, i)
        if 'rel_class_info_per_query' in self._metrics:
            self._evaluators['rel_class_info_per_query'].calculate(global_container, local_container, mode)
        if 'recall_per_class' in self._metrics:
            self._evaluators['recall_per_class'].calculate(self.cfg, global_container, local_container, mode, i)
        if 'SGNoGraphConstraintRecall' in self._metrics:
            # No Graph Constraint
            self._evaluators['SGNoGraphConstraintRecall'].calculate_recall(global_container, local_container, mode)
        if 'SGPairAccuracy' in self._metrics:
            # GT Pair Accuracy
            self._evaluators['SGPairAccuracy'].calculate_recall(global_container, local_container, mode)
        if 'SGMeanRecall' in self._metrics:
            # Mean Recall
            self._evaluators['SGMeanRecall'].collect_mean_recall_items(global_container, local_container, mode)
        if 'SGZeroShotRecall' in self._metrics:
            # Zero shot Recall
            self._evaluators['SGZeroShotRecall'].calculate_recall(global_container, local_container, mode, i)


class SceneGraphEvaluation(ABC):
    def __init__(self, result_dict):
        super().__init__()
        self.result_dict = result_dict

    @abstractmethod
    def register_container(self, mode, cfg, total):
        print("Register Result Container")

    @abstractmethod
    def generate_print_string(self, mode):
        print("Generate Print String")


@SCENEGRAPH_METRIC_REGISTRY.register()
class query_count_per_rel_class(SceneGraphEvaluation):
    def __init__(self, cfg, result_dict, dataset_name):
        super().__init__(result_dict)

    def register_container(self, mode, cfg, total):
        query_num = cfg.MODEL.DECODER.NUM_QUERIES * cfg.MODEL.DECODER.RELATION_MULTIPLIER
        num_rel_category = cfg.MODEL.DECODER.NUM_RELATION_CLASSES
        self.result_dict['query_count_per_rel_class'] = _per_k(lambda: torch.zeros(num_rel_category, query_num))
        self.result_dict['gt_match_query_per_image'] = {}

    def generate_print_string(self, mode):
        pass

    def calculate(self, global_container, local_container, mode, i):
        _, index_list = _match_predictions(global_container, local_container, mode)
        rel_labels = local_container['rel_labels']
        query_index = local_container['query_index']

        self.result_dict['gt_match_query_per_image'][i] = index_list
        for k in self.result_dict['query_count_per_rel_class']:
            for index in index_list[index_list < k]:
                self.result_dict['query_count_per_rel_class'][k][rel_labels[index]][query_index[index]] += 1


@SCENEGRAPH_METRIC_REGISTRY.register()
class rel_class_info_per_query(SceneGraphEvaluation):
    def __init__(self, cfg, result_dict, dataset_name):
        super().__init__(result_dict)

    def register_container(self, mode, cfg, total):
        query_num = cfg.MODEL.DECODER.NUM_QUERIES * cfg.MODEL.DECODER.RELATION_MULTIPLIER
        num_rel_category = cfg.MODEL.DECODER.NUM_RELATION_CLASSES
        self.result_dict['rel_class_count_per_query'] = _per_k(lambda: torch.zeros(query_num, num_rel_category))
        self.result_dict['rel_class_logit_per_query'] = _per_k(lambda: torch.zeros(query_num, num_rel_category + 1))

    def generate_print_string(self, mode):
        pass

    def calculate(self, global_container, local_container, mode):
        _, index_list = _match_predictions(global_container, local_container, mode)
        rel_scores = local_container['rel_scores']
        rel_labels = local_container['rel_labels']
        query_index = local_container['query_index']

        for k in self.result_dict['rel_class_count_per_query']:
            for index in index_list[index_list < k]:
                self.result_dict['rel_class_count_per_query'][k][query_index[index]][rel_labels[index]] += 1
                self.result_dict['rel_class_logit_per_query'][k][query_index[index]].add_(torch.tensor(rel_scores[index]))


@SCENEGRAPH_METRIC_REGISTRY.register()
class recall_per_class(SceneGraphEvaluation):
    def __init__(self, cfg, result_dict, dataset_name):
        super().__init__(result_dict)

    def register_container(self, mode, cfg, total):
        num_rel_category = cfg.MODEL.DECODER.NUM_RELATION_CLASSES
        self.result_dict['count_per_class'] = torch.zeros(num_rel_category, total)
        self.result_dict['hit_per_class'] = _per_k(lambda: torch.zeros(num_rel_category, total))
        self.result_dict['gt_pair'] = {i: {} for i in range(total)}
        self.result_dict['gt_pair_count'] = {i: 0 for i in range(total)}
        self.result_dict['pred_pair'] = _per_k(lambda: {i: {} for i in range(total)})
        self.result_dict['pred_pair_count'] = _per_k(lambda: {i: 0 for i in range(total)})

    def generate_print_string(self, mode, cfg, total):
        num_rel_category = cfg.MODEL.DECODER.NUM_RELATION_CLASSES
        result_str = 'recall_per_class\n'
        for k in self.result_dict['hit_per_class']:
            result_str += 'R @ %d\n' % (k)
            for predicate_num in range(num_rel_category):
                counts = self.result_dict['count_per_class'][predicate_num]
                hits = self.result_dict['hit_per_class'][k][predicate_num]
                per_class_recall = []
                for j in range(total):
                    count = counts[j]
                    hit = hits[j]
                    if count > 0:
                        per_class_recall.append(hit / count)
                mean_recall = np.mean(per_class_recall) if per_class_recall else float('nan')
                result_str += '%15s: %6.3f; ' % (idx2predicate[predicate_num], mean_recall)
            result_str += '\n'
        return result_str

    def calculate(self, cfg, global_container, local_container, mode, i):
        num_rel_category = cfg.MODEL.DECODER.NUM_RELATION_CLASSES
        pred_to_gt, _ = _match_predictions(global_container, local_container, mode)
        gt_rels = local_container['gt_rels']

        for predicate in gt_rels[:, 2]:
            self.result_dict['count_per_class'][predicate][i] += 1

        for gt_rel in gt_rels:
            subj, obj, predicate = gt_rel[0], gt_rel[1], gt_rel[2]
            _add_pair_count(self.result_dict['gt_pair'][i], subj, obj, predicate, num_rel_category, 1)
        self.result_dict['gt_pair_count'][i] = len(gt_rels)

        for k in self.result_dict['hit_per_class']:
            match = _union_of_matches(pred_to_gt, k)
            match_count = reduce(lambda a, b: a + b, pred_to_gt[:k])
            for gt_index in match:
                match_subj, match_obj, match_predicate = gt_rels[int(gt_index), 0], gt_rels[int(gt_index), 1], gt_rels[int(gt_index), 2]
                self.result_dict['hit_per_class'][k][match_predicate][i] += 1
                _add_pair_count(self.result_dict['pred_pair'][k][i], match_subj, match_obj, match_predicate,
                                num_rel_category, match_count.count(gt_index))
            self.result_dict['pred_pair_count'][k][i] = len(match_count)


# Traditional Recall, implement based on:
# https://github.com/rowanz/neural-motifs
@SCENEGRAPH_METRIC_REGISTRY.register()
class SGRecall(SceneGraphEvaluation):
    def __init__(self, cfg, result_dict, dataset_name):
        super().__init__(result_dict)

    def register_container(self, mode, cfg, total):
        self.result_dict[mode + '_recall'] = _per_k(list)

    def generate_print_string(self, mode):
        result_str = 'SGG eval: '
        for k, v in self.result_dict[mode + '_recall'].items():
            result_str += '    R @ %d: %.4f; ' % (k, np.mean(v))
        result_str += ' for mode=%s, type=Recall(Main).' % mode
        result_str += '\n'
        return result_str

    def calculate_recall(self, global_container, local_container, mode):
        pred_to_gt, _ = _match_predictions(global_container, local_container, mode)
        gt_rels = local_container['gt_rels']

        for k in self.result_dict[mode + '_recall']:
            match = _union_of_matches(pred_to_gt, k)
            rec_i = float(len(match)) / float(gt_rels.shape[0])
            self.result_dict[mode + '_recall'][k].append(rec_i)
        return local_container


# No Graph Constraint Recall, implement based on:
# https://github.com/rowanz/neural-motifs
@SCENEGRAPH_METRIC_REGISTRY.register()
class SGNoGraphConstraintRecall(SceneGraphEvaluation):
    def __init__(self, cfg, result_dict, dataset_name):
        super().__init__(result_dict)

    def register_container(self, mode, cfg, total):
        self.result_dict[mode + '_recall_nogc'] = _per_k(list)

    def generate_print_string(self, mode):
        result_str = 'SGG eval: '
        for k, v in self.result_dict[mode + '_recall_nogc'].items():
            result_str += ' ng-R @ %d: %.4f; ' % (k, np.mean(v))
        result_str += ' for mode=%s, type=No Graph Constraint Recall(Main).' % mode
        result_str += '\n'
        return result_str

    def calculate_recall(self, global_container, local_container, mode):
        obj_scores = local_container['obj_scores']
        pred_rel_inds = local_container['pred_rel_inds']
        rel_scores = local_container['rel_scores']
        pred_boxes = local_container['pred_boxes']
        pred_classes = local_container['pred_classes']
        gt_rels = local_container['gt_rels']

        obj_scores_per_rel = obj_scores[pred_rel_inds].prod(1)
        nogc_overall_scores = obj_scores_per_rel[:, None] * rel_scores[:, :-1] # Backround index at the end
        nogc_score_inds = argsort_desc(nogc_overall_scores)[:100]
        nogc_pred_rels = np.column_stack((pred_rel_inds[nogc_score_inds[:, 0]], nogc_score_inds[:, 1]))
        nogc_pred_scores = rel_scores[nogc_score_inds[:, 0], nogc_score_inds[:, 1]]

        nogc_pred_triplets, nogc_pred_triplet_boxes, _ = _triplet(
            nogc_pred_rels, pred_classes, pred_boxes, nogc_pred_scores, obj_scores
        )

        # No Graph Constraint
        gt_triplets = local_container['gt_triplets']
        gt_triplet_boxes = local_container['gt_triplet_boxes']
        iou_thres = global_container['iou_thres']

        nogc_pred_to_gt, index_list, recall_per_class_index = _compute_pred_matches(
            gt_triplets,
            nogc_pred_triplets,
            gt_triplet_boxes,
            nogc_pred_triplet_boxes,
            iou_thres,
            phrdet=mode == 'phrdet',
        )

        local_container['nogc_pred_to_gt'] = nogc_pred_to_gt

        for k in self.result_dict[mode + '_recall_nogc']:
            match = _union_of_matches(nogc_pred_to_gt, k)
            rec_i = float(len(match)) / float(gt_rels.shape[0])
            self.result_dict[mode + '_recall_nogc'][k].append(rec_i)

        return local_container


# Zero Shot Scene Graph
# Only calculate the triplet that not occurred in the training set
@SCENEGRAPH_METRIC_REGISTRY.register()
class SGZeroShotRecall(SceneGraphEvaluation):
    def __init__(self, cfg, result_dict, dataset_name):
        super().__init__(result_dict)

    def register_container(self, mode, cfg, total):
        self.result_dict[mode + '_zeroshot_recall'] = _per_k(list)
        self.result_dict[mode + '_zs_id'] = _per_k(list)

    def generate_print_string(self, mode):
        result_str = 'SGG eval: '
        for k, v in self.result_dict[mode + '_zeroshot_recall'].items():
            result_str += '   zR @ %d: %.4f; ' % (k, np.mean(v))
        result_str += ' for mode=%s, type=Zero Shot Recall.' % mode
        result_str += '\n'
        return result_str

    def prepare_zeroshot(self, global_container, local_container):
        gt_rels = local_container['gt_rels']
        gt_classes = local_container['gt_classes']
        zeroshot_triplets = global_container['zeroshot_triplet']

        sub_id, ob_id, pred_label = gt_rels[:, 0], gt_rels[:, 1], gt_rels[:, 2]
        gt_triplets = np.column_stack((gt_classes[sub_id], gt_classes[ob_id], pred_label))  # num_rel, 3

        self.zeroshot_idx = np.where(intersect_2d(gt_triplets, zeroshot_triplets).sum(-1) > 0)[0].tolist()

    def calculate_recall(self, global_container, local_container, mode, i):
        pred_to_gt = local_container['pred_to_gt']

        if len(self.zeroshot_idx) > 0:
            for k in self.result_dict[mode + '_zeroshot_recall']:
                # Zero Shot Recall
                match = _union_of_matches(pred_to_gt, k)
                if not isinstance(match, (list, tuple)):
                    match_list = match.tolist()
                else:
                    match_list = match
                zeroshot_match = len(self.zeroshot_idx) + len(match_list) - len(set(self.zeroshot_idx + match_list))
                zero_rec_i = float(zeroshot_match) / float(len(self.zeroshot_idx))
                self.result_dict[mode + '_zeroshot_recall'][k].append(zero_rec_i)
                self.result_dict[mode + '_zs_id'][k].append(i)


# Give Ground Truth Object-Subject Pairs
# Calculate Recall for SG-Cls and Pred-Cls
# Only used in https://github.com/NVIDIA/ContrastiveLosses4VRD for sgcls and predcls
@SCENEGRAPH_METRIC_REGISTRY.register()
class SGPairAccuracy(SceneGraphEvaluation):
    def __init__(self, cfg, result_dict, dataset_name):
        super().__init__(result_dict)

    def register_container(self, mode, cfg, total):
        self.result_dict[mode + '_accuracy_hit'] = _per_k(list)
        self.result_dict[mode + '_accuracy_count'] = _per_k(list)

    def generate_print_string(self, mode):
        result_str = 'SGG eval: '
        for k, v in self.result_dict[mode + '_accuracy_hit'].items():
            a_hit = np.mean(v)
            a_count = np.mean(self.result_dict[mode + '_accuracy_count'][k])
            result_str += '    A @ %d: %.4f; ' % (k, a_hit / a_count)
        result_str += ' for mode=%s, type=TopK Accuracy.' % mode
        result_str += '\n'
        return result_str

    def prepare_gtpair(self, local_container):
        pred_pair_idx = local_container['pred_rel_inds'][:, 0] * 1024 + local_container['pred_rel_inds'][:, 1]
        gt_pair_idx = local_container['gt_rels'][:, 0] * 1024 + local_container['gt_rels'][:, 1]
        self.pred_pair_in_gt = (pred_pair_idx[:, None] == gt_pair_idx[None, :]).sum(-1) > 0

    def calculate_recall(self, global_container, local_container, mode):
        pred_to_gt = local_container['pred_to_gt']
        gt_rels = local_container['gt_rels']

        # to calculate accuracy, only consider those gt pairs
        # This metric is used by "Graphical Contrastive Losses for Scene Graph Parsing"
        # for sgcls and predcls
        if mode != 'sgdet':
            gt_pair_pred_to_gt = [p for p, flag in zip(pred_to_gt, self.pred_pair_in_gt) if flag]
            for k in self.result_dict[mode + '_accuracy_hit']:
                if len(gt_pair_pred_to_gt) > 0:
                    gt_pair_match = _union_of_matches(gt_pair_pred_to_gt, k)
                else:
                    gt_pair_match = []
                self.result_dict[mode + '_accuracy_hit'][k].append(float(len(gt_pair_match)))
                self.result_dict[mode + '_accuracy_count'][k].append(float(gt_rels.shape[0]))


# Mean Recall: Proposed in:
# https://arxiv.org/pdf/1812.01880.pdf CVPR, 2019
@SCENEGRAPH_METRIC_REGISTRY.register()
class SGMeanRecall(SceneGraphEvaluation):
    def __init__(self, cfg, result_dict, dataset_name, print_detail=True):
        super().__init__(result_dict)
        self.num_rel = cfg.MODEL.DECODER.NUM_RELATION_CLASSES
        self.print_detail = print_detail
        self.rel_name_list = MetadataCatalog.get(dataset_name).predicate_classes # remove __background__
        self.long_tail_to_rel_mapper = ['b', 't', 't', 't', 'b', 'b', 'b', 'h', 'b', 't', 'b', 't', 't', 't', 't', 'b',
                                        't', 't', 'b', 'h', 'b', 'h', 'b', 't', 'b', 't', 't', 't', 'h', 'h', 'h', 't', 'b',
                                        't', 'b', 't', 't', 'b', 't', 'b', 'b', 't', 'b', 't', 't', 'b', 'b', 'h', 'b', 'b']

    def register_container(self, mode, cfg, total):
        self.result_dict[mode + '_mean_recall'] = _per_k(lambda: 0.0)
        self.result_dict[mode + '_mean_recall_collect'] = _per_k(lambda: [[] for i in range(self.num_rel)])
        self.result_dict[mode + '_mean_recall_list'] = _per_k(list)
        self.result_dict[mode + '_longtail_mean_recall'] = _per_k(lambda: {'h': [], 'b': [], 't': []})

    def generate_print_string(self, mode):
        result_str = 'SGG eval: '
        for k, v in self.result_dict[mode + '_mean_recall'].items():
            result_str += '   mR @ %d: %.4f; ' % (k, float(v))
        result_str += ' for mode=%s, type=Mean Recall.' % mode
        result_str += '\n'
        if self.print_detail:
            result_str += '----------------------- Details ------------------------\n'
            for n, r in zip(self.rel_name_list, self.result_dict[mode + '_mean_recall_list'][100]):
                result_str += '({}:{:.4f}) '.format(str(n), r)
            result_str += '\n'
            result_str += '----------------------- Long-tail Details ------------------------\n'
            for group in ['h', 'b', 't']:
                result_str += 'Group: %s; ' % group + 'mR: {:.4f}; '.format(float(self.result_dict[mode + '_longtail_mean_recall'][100][group]))
                result_str += '\n'
            result_str += '--------------------------------------------------------\n'

        return result_str

    def collect_mean_recall_items(self, global_container, local_container, mode):
        pred_to_gt = local_container['pred_to_gt']
        gt_rels = local_container['gt_rels']

        # NOTE: by kaihua, calculate Mean Recall for each category independently
        # this metric is proposed by: CVPR 2019 oral paper "Learning to Compose Dynamic Tree Structures for Visual Contexts"
        recall_count = [0] * self.num_rel
        for local_label in gt_rels[:, 2]:
            recall_count[int(local_label)] += 1

        for k in self.result_dict[mode + '_mean_recall_collect']:
            match = _union_of_matches(pred_to_gt, k)
            recall_hit = [0] * self.num_rel
            for gt_index in match:
                local_label = gt_rels[int(gt_index), 2]
                recall_hit[int(local_label)] += 1

            for n in range(self.num_rel):
                if recall_count[n] > 0:
                    self.result_dict[mode + '_mean_recall_collect'][k][n].append(float(recall_hit[n] / recall_count[n]))

    def calculate_mean_recall(self, mode):
        for k in self.result_dict[mode + '_mean_recall']:
            sum_recall = 0
            for idx in range(self.num_rel):
                if len(self.result_dict[mode + '_mean_recall_collect'][k][idx]) == 0:
                    tmp_recall = 0.0
                else:
                    tmp_recall = np.mean(self.result_dict[mode + '_mean_recall_collect'][k][idx])
                self.result_dict[mode + '_mean_recall_list'][k].append(tmp_recall)
                # Get the long-tail mean recall
                self.result_dict[mode + '_longtail_mean_recall'][k][self.long_tail_to_rel_mapper[idx]].append(tmp_recall)
                sum_recall += tmp_recall

            self.result_dict[mode + '_mean_recall'][k] = sum_recall / float(self.num_rel)
            for group in ('h', 'b', 't'):
                self.result_dict[mode + '_longtail_mean_recall'][k][group] = np.mean(self.result_dict[mode + '_longtail_mean_recall'][k][group])


def _triplet(relations, classes, boxes, predicate_scores=None, class_scores=None):
    sub_id, ob_id, pred_label = relations[:, 0], relations[:, 1], relations[:, 2]
    triplets = np.column_stack((classes[sub_id], pred_label, classes[ob_id]))
    triplet_boxes = np.column_stack((boxes[sub_id], boxes[ob_id]))

    triplet_scores = None
    if predicate_scores is not None and class_scores is not None:
        triplet_scores = np.column_stack((
            class_scores[sub_id], predicate_scores, class_scores[ob_id],
        ))

    return triplets, triplet_boxes, triplet_scores


def _float_if_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.float()
    return value


def _resize_instance_with_keep(results, output_height, output_width, mask_threshold=0.5):
    # Converts integer tensors to float temporaries
    #   to ensure true division is performed when
    #   computing scale_x and scale_y.
    scale_x, scale_y = (
        _float_if_tensor(output_width) / results.image_size[1],
        _float_if_tensor(output_height) / results.image_size[0],
    )
    results = Instances((output_height, output_width), **results.get_fields())

    if results.has("gt_boxes"):
        output_boxes = results.gt_boxes
    elif results.has("pred_boxes"):
        output_boxes = results.pred_boxes
    elif results.has("proposal_boxes"):
        output_boxes = results.proposal_boxes
    else:
        raise ValueError("The instances need one of the fields gt_boxes, pred_boxes or proposal_boxes")

    output_boxes.scale(scale_x, scale_y)
    output_boxes.clip(results.image_size)

    keep = output_boxes.nonempty()
    results = results[keep]

    if results.has("pred_masks"):
        results.pred_masks = retry_if_cuda_oom(paste_masks_in_image)(
            results.pred_masks[:, 0, :, :],  # N, 1, M, M
            results.pred_boxes,
            results.image_size,
            threshold=mask_threshold,
        )

    if results.has("pred_keypoints"):
        results.pred_keypoints[:, :, 0] *= scale_x
        results.pred_keypoints[:, :, 1] *= scale_y

    return results, keep


def resize_instance(results, output_height, output_width, mask_threshold=0.5):
    return _resize_instance_with_keep(results, output_height, output_width, mask_threshold)[0]


def _remap_relations(relations, keep):
    # Objects that were dropped take their relations with them, the others get their new index
    if keep.all():
        return relations
    keep = keep.to(relations.device)
    new_index = keep.long().cumsum(0) - 1
    relations = relations[keep[relations[:, 0]] & keep[relations[:, 1]]].clone()
    relations[:, 0] = new_index[relations[:, 0]]
    relations[:, 1] = new_index[relations[:, 1]]
    return relations


def _compute_pred_matches(gt_triplets, pred_triplets,
                          gt_boxes, pred_boxes, iou_thres, phrdet=False):
    # This performs a matrix multiplication-esque thing between the two arrays
    # Instead of summing, we want the equality, so we reduce in that way
    # The rows correspond to GT triplets, columns to pred triplets
    index_list = []
    recall_per_class_index = []
    keeps = intersect_2d(gt_triplets, pred_triplets)
    gt_has_match = keeps.any(1)
    pred_to_gt = [[] for x in range(pred_boxes.shape[0])]
    for gt_ind, gt_box, keep_inds in zip(np.where(gt_has_match)[0],
                                         gt_boxes[gt_has_match],
                                         keeps[gt_has_match],
                                         ):
        boxes = pred_boxes[keep_inds]
        if phrdet:
            # Evaluate where the union box > 0.5
            gt_box_union = gt_box.reshape((2, 4))
            gt_box_union = np.concatenate((gt_box_union.min(0)[:2], gt_box_union.max(0)[2:]), 0)

            box_union = boxes.reshape((-1, 2, 4))
            box_union = np.concatenate((box_union.min(1)[:, :2], box_union.max(1)[:, 2:]), 1)

            inds = (pairwise_iou(Boxes(gt_box_union[None]), Boxes(box_union))[0] >= iou_thres).numpy()

        else:
            #FIXME Check for indexing
            sub_iou = pairwise_iou(Boxes(gt_box[None, :4]), Boxes(boxes[:, :4]))[0]
            obj_iou = pairwise_iou(Boxes(gt_box[None, 4:]), Boxes(boxes[:, 4:]))[0]

            inds = ((sub_iou >= iou_thres) & (obj_iou >= iou_thres)).numpy()
        for order, i in enumerate(np.where(keep_inds)[0][inds]):
            if order == 0:
                recall_per_class_index.append(i)
            pred_to_gt[i].append(int(gt_ind))
            index_list.append(i)
    index_list = np.array(index_list)
    recall_per_class_index = np.array(recall_per_class_index)
    return pred_to_gt, index_list, recall_per_class_index


def build_scenegraph_evaluators(metrics, cfg, result_dict, dataset_name):
    evaluators = {}
    for name in metrics:
        evaluators[name] = SCENEGRAPH_METRIC_REGISTRY.get(name)(cfg, result_dict, dataset_name)

    return evaluators
