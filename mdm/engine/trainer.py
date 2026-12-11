import itertools
import logging
import os
import time
import weakref
from collections import OrderedDict
from contextlib import nullcontext

import torch
from torch.amp import autocast

from fvcore.nn.precise_bn import get_bn_modules

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.engine import AMPTrainer, DefaultTrainer, SimpleTrainer, create_ddp_model, hooks
from detectron2.evaluation import COCOEvaluator, print_csv_format
from detectron2.modeling import build_model
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.events import get_event_storage
from detectron2.utils.logger import setup_logger
from detectron2.utils.registry import Registry

from mdm.checkpoint import PeriodicCheckpointerWithEval
from mdm.evaluation import SceneGraphEvaluator, scenegraph_inference_on_dataset
from mdm.data.dataset_mapper import DATASET_MAPPER_REGISTRY
from mdm.engine.ema import may_get_ema_checkpointer, may_build_model_ema, apply_model_ema_and_restore, EMAHook

TRAINER_REGISTRY = Registry("TRAINER")

NORM_MODULE_TYPES = (
    torch.nn.BatchNorm1d,
    torch.nn.BatchNorm2d,
    torch.nn.BatchNorm3d,
    torch.nn.SyncBatchNorm,
    # NaiveSyncBatchNorm inherits from BatchNorm2d
    torch.nn.GroupNorm,
    torch.nn.InstanceNorm1d,
    torch.nn.InstanceNorm2d,
    torch.nn.InstanceNorm3d,
    torch.nn.LayerNorm,
    torch.nn.LocalResponseNorm,
)


def build_param_groups(cfg, model):
    weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
    weight_decay_embed = cfg.SOLVER.WEIGHT_DECAY_EMBED

    defaults = {}
    defaults["lr"] = cfg.SOLVER.BASE_LR
    defaults["weight_decay"] = cfg.SOLVER.WEIGHT_DECAY

    params = []
    memo = set()
    for module_name, module in model.named_modules():
        for module_param_name, value in module.named_parameters(recurse=False):
            if not value.requires_grad:
                continue
            # Avoid duplicating parameters
            if value in memo:
                continue
            memo.add(value)

            hyperparams = dict(defaults)
            if "backbone" in module_name:
                hyperparams["lr"] = hyperparams["lr"] * cfg.SOLVER.BACKBONE_MULTIPLIER
            if (
                "relative_position_bias_table" in module_param_name
                or "absolute_pos_embed" in module_param_name
            ):
                print(module_param_name)
                hyperparams["weight_decay"] = 0.0
            if isinstance(module, NORM_MODULE_TYPES):
                hyperparams["weight_decay"] = weight_decay_norm
            if isinstance(module, torch.nn.Embedding):
                hyperparams["weight_decay"] = weight_decay_embed
            params.append({"params": [value], **hyperparams})
    return params


def full_model_gradient_clipping(optimizer_class, clip_norm_val):
    # detectron2 doesn't have full model gradient clipping now
    class FullModelGradientClippingOptimizer(optimizer_class):
        def step(self, closure=None):
            all_params = itertools.chain(*[x["params"] for x in self.param_groups])
            torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
            super().step(closure=closure)

    return FullModelGradientClippingOptimizer


@TRAINER_REGISTRY.register()
class DiffusionTrainer(DefaultTrainer):
    def __init__(self, cfg):
        super(DefaultTrainer, self).__init__()
        logger = logging.getLogger("detectron2")
        if not logger.isEnabledFor(logging.INFO):  # setup_logger is not called for d2
            setup_logger()
        cfg = DefaultTrainer.auto_scale_workers(cfg, comm.get_world_size())

        # Assume these objects must be constructed in this order.
        model = self.build_model(cfg)
        optimizer = self.build_optimizer(cfg, model)
        data_loader = self.build_train_loader(cfg)

        model = create_ddp_model(model, broadcast_buffers=False)
        self._trainer = (AMPTrainer if cfg.SOLVER.AMP.ENABLED else SimpleTrainer)(
            model, data_loader, optimizer
        )

        self.scheduler = self.build_lr_scheduler(cfg, optimizer)

        # add model EMA
        self.checkpointer = DetectionCheckpointer(
            # Assume you want to save checkpoints together with logs/statistics
            model,
            cfg.OUTPUT_DIR,
            trainer=weakref.proxy(self),
            **may_get_ema_checkpointer(cfg, model),
        )
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.cfg = cfg
        self.num_batches_before_grad_step = cfg.SOLVER.NUM_BATCHES_BEFORE_GRAD_STEP
        self._trainer.optimizer.zero_grad()
        self.amp_enabled = cfg.SOLVER.AMP.ENABLED
        self.register_hooks(self.build_hooks())

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        if 'coco' in dataset_name:
            return COCOEvaluator(dataset_name, output_dir=output_folder)
        if 'VG' in dataset_name:
            if cfg.DATASETS.VISUAL_GENOME.PRETRAIN:
                return COCOEvaluator(dataset_name, output_dir=output_folder)
            return SceneGraphEvaluator(dataset_name, cfg, True, output_folder)
        raise NotImplementedError

    @classmethod
    def build_mapper(cls, cfg, is_train):
        return DATASET_MAPPER_REGISTRY.get(cfg.DATASETS.MAPPER)(cfg, is_train)

    @classmethod
    def build_train_loader(cls, cfg):
        return build_detection_train_loader(cfg, mapper=cls.build_mapper(cfg, True))

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        return build_detection_test_loader(cfg, dataset_name, mapper=cls.build_mapper(cfg, False))

    @classmethod
    def build_model(cls, cfg):
        model = build_model(cfg)
        logger = logging.getLogger(__name__)
        logger.info("Model:\n{}".format(model))
        # add model EMA if enabled
        may_build_model_ema(cfg, model)
        return model

    @classmethod
    def do_test(cls, cfg, model, evaluators=None):
        # model with ema weights
        logger = logging.getLogger("detectron2")
        if cfg.MODEL_EMA.ENABLED:
            logger.info("Run evaluation with EMA.")
            context = apply_model_ema_and_restore(model)
        else:
            context = nullcontext()
        with context:
            return cls.test(cfg, model, evaluators=evaluators)

    def run_step(self):
        assert self._trainer.model.training, "[SimpleTrainer] model was changed to eval mode!"
        self._trainer.iter = self.iter
        start = time.perf_counter()

        data = next(self._trainer._data_loader_iter)
        data_time = time.perf_counter() - start

        if self._is_update_step():
            loss_dict = self._forward_backward(data)
            if self.amp_enabled and self._trainer.log_grad_scaler:
                storage = get_event_storage()
                storage.put_scalar("[metric]grad_scaler", self._trainer.grad_scaler.get_scale())
            self._trainer.after_backward()

            self._log_metrics(loss_dict, data_time)
            self._optimizer_step()
        else:
            # The gradients are only synchronized on the step that updates the weights
            with self._no_sync():
                self._forward_backward(data)
                self._trainer.after_backward()

    def _no_sync(self):
        model = self._trainer.model
        # With one process the model is not wrapped, there is nothing to synchronize
        return model.no_sync() if hasattr(model, "no_sync") else nullcontext()

    def _is_update_step(self):
        return self._trainer.iter % self.num_batches_before_grad_step == (self.num_batches_before_grad_step - 1)

    def _compute_losses(self, data):
        loss_dict = self._trainer.model(data)
        if isinstance(loss_dict, torch.Tensor):
            return loss_dict, {"total_loss": loss_dict}
        return sum(loss_dict.values()), loss_dict

    def _forward_backward(self, data):
        if self.amp_enabled:
            with autocast('cuda', dtype=self._trainer.precision):
                losses, loss_dict = self._compute_losses(data)
            losses = losses / self.num_batches_before_grad_step
            self._trainer.grad_scaler.scale(losses).backward()
        else:
            losses, loss_dict = self._compute_losses(data)
            losses = losses / self.num_batches_before_grad_step
            losses.backward()
        return loss_dict

    def _log_metrics(self, loss_dict, data_time):
        if self._trainer.async_write_metrics:
            # write metrics asynchronically
            self._trainer.concurrent_executor.submit(
                self._trainer._write_metrics, loss_dict, data_time, iter=self._trainer.iter
            )
        else:
            self._trainer._write_metrics(loss_dict, data_time)

    def _optimizer_step(self):
        if self.amp_enabled:
            self._trainer.grad_scaler.step(self._trainer.optimizer)
            self._trainer.grad_scaler.update()
        else:
            self._trainer.optimizer.step()
        self._trainer.optimizer.zero_grad()

    def after_step(self):
        for h in self._hooks:
            # The EMA only changes on the steps that update the weights
            if isinstance(h, EMAHook) and not self._is_update_step():
                continue
            h.after_step()

    def build_hooks(self):
        cfg = self.cfg.clone()
        cfg.defrost()
        cfg.DATALOADER.NUM_WORKERS = 0  # save some memory and time for PreciseBN

        ret = [hooks.IterationTimer()]
        if cfg.MODEL_EMA.ENABLED:
            ret.append(EMAHook(self.cfg, self.model))  # add EMA hook
        ret.append(hooks.LRScheduler())
        if cfg.TEST.PRECISE_BN.ENABLED and get_bn_modules(self.model):
            ret.append(
                hooks.PreciseBN(
                    # Run at the same freq as (but before) evaluation.
                    cfg.TEST.EVAL_PERIOD,
                    self.model,
                    # Build a new data loader to not affect training
                    self.build_train_loader(cfg),
                    cfg.TEST.PRECISE_BN.NUM_ITER,
                )
            )

        # Do PreciseBN before checkpointer, because it updates the model and need to
        # be saved by checkpointer.
        # This is not always the best: if checkpointing has a different frequency,
        # some checkpoints may have more precise statistics than others.
        if comm.is_main_process():
            ret.append(hooks.PeriodicCheckpointer(self.checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD))

        def test_and_save_results():
            self._last_eval_results = self.do_test(self.cfg, self.model)
            return self._last_eval_results

        # Do evaluation after checkpointer, because then if it fails,
        # we can use the saved checkpoint to debug.
        ret.append(PeriodicCheckpointerWithEval(cfg.TEST.EVAL_PERIOD, test_and_save_results, self.checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD, max_to_keep=1))
        if comm.is_main_process():
            # run writers in the end, so that evaluation metrics are written
            ret.append(hooks.PeriodicWriter(self.build_writers(), period=20))
        return ret

    @classmethod
    def build_optimizer(cls, cfg, model):
        params = build_param_groups(cfg, model)

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer_class = torch.optim.SGD
            extra_args = {"momentum": cfg.SOLVER.MOMENTUM}
        elif optimizer_type == "ADAMW":
            optimizer_class = torch.optim.AdamW
            extra_args = {}
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")

        clip = cfg.SOLVER.CLIP_GRADIENTS
        if clip.ENABLED and clip.CLIP_TYPE == "full_model" and clip.CLIP_VALUE > 0.0:
            optimizer_class = full_model_gradient_clipping(optimizer_class, clip.CLIP_VALUE)
        optimizer = optimizer_class(params, cfg.SOLVER.BASE_LR, **extra_args)
        if not clip.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

    @classmethod
    def test(cls, cfg, model, evaluators=None):
        dataset_name = cfg.DATASETS.TEST[0]
        if ('VG' not in dataset_name) or cfg.DATASETS.VISUAL_GENOME.PRETRAIN:
            return super().test(cfg, model, evaluators)

        logger = logging.getLogger(__name__)
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        results = OrderedDict()
        for dataset_name in cfg.DATASETS.TEST:
            data_loader = cls.build_test_loader(cfg, dataset_name)
            evaluator = SceneGraphEvaluator(dataset_name, cfg, True, output_folder)
            results_i = scenegraph_inference_on_dataset(cfg, model, data_loader, evaluator)

            results[dataset_name] = results_i
            if comm.is_main_process():
                assert isinstance(
                    results_i, dict
                ), "Evaluator must return a dict on the main process. Got {} instead.".format(
                    results_i
                )
                logger.info("Evaluation results for {} in csv format:".format(dataset_name))
                print_csv_format(results_i)
        comm.synchronize()
        if len(results) == 1:
            results = list(results.values())[0]
        return results
