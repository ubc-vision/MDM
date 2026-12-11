# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved


import copy
import itertools
import logging
from contextlib import contextmanager

import torch
from detectron2.engine.train_loop import HookBase
from torch.nn.parallel import DistributedDataParallel


logger = logging.getLogger(__name__)

# Cached values that the model recomputes, they are not part of the EMA
SKIPPED_NAMES = ('cached_freqs', 'cached_scales', 'empty_rel_weight')


def is_skipped(name):
    return any(skipped in name for skipped in SKIPPED_NAMES)


class EMAState(object):
    def __init__(self):
        self.state = {}

    @classmethod
    def FromModel(cls, model, device=""):
        ret = cls()
        ret.save_from(model, device)
        return ret

    def save_from(self, model, device=""):
        for name, val in self.tracked_state(model):
            val = val.detach().clone()
            self.state[name] = val.to(device) if device else val

    def apply_to(self, model):
        with torch.no_grad():
            for name, val in self.tracked_state(model):
                assert (
                    name in self.state
                ), f"Name {name} not existed, available names {self.state.keys()}"
                val.copy_(self.state[name])

    @contextmanager
    def apply_and_restore(self, model):
        old_state = EMAState.FromModel(model, self.device)
        try:
            self.apply_to(model)
            yield old_state
        finally:
            old_state.apply_to(model)

    def get_ema_model(self, model):
        ret = copy.deepcopy(model)
        self.apply_to(ret)
        return ret

    @property
    def device(self):
        if not self.has_inited():
            return None
        return next(iter(self.state.values())).device

    def to(self, device):
        for name in self.state:
            self.state[name] = self.state[name].to(device)
        return self

    def has_inited(self):
        return bool(self.state)

    def clear(self):
        self.state.clear()
        return self

    def get_model_state_iterator(self, model):
        param_iter = model.named_parameters()
        buffer_iter = model.named_buffers()
        return itertools.chain(param_iter, buffer_iter)

    def tracked_state(self, model):
        for name, val in self.get_model_state_iterator(model):
            if not is_skipped(name):
                yield name, val

    def state_dict(self):
        return self.state

    def load_state_dict(self, state_dict, strict=True):
        # state_dict can be this object's own state, which clear() would empty
        state_dict = dict(state_dict)
        self.clear()
        self.state.update(state_dict)
        return torch.nn.modules.module._IncompatibleKeys(
            missing_keys=[], unexpected_keys=[]
        )

    def __repr__(self):
        return f"EMAState(state=[{','.join(self.state.keys())}])"


class EMAUpdater(object):
    def __init__(self, state, decay=0.9999, device=""):
        self.decay = decay
        self.device = device

        self.state = state

    def init_state(self, model):
        self.state.clear()
        self.state.save_from(model, self.device)

    def update(self, model):
        with torch.no_grad():
            for name, val in self.state.tracked_state(model):
                ema_val = self.state.state[name]
                if self.device:
                    val = val.to(self.device)
                if ema_val.is_floating_point() or ema_val.is_complex():
                    ema_val.copy_(ema_val * self.decay + val * (1.0 - self.decay))
                else:
                    # Counters (like num_batches_tracked) cannot be averaged, they follow the model
                    ema_val.copy_(val)


def add_model_ema_configs(_C):
    _C.MODEL_EMA = type(_C)()
    _C.MODEL_EMA.ENABLED = True
    _C.MODEL_EMA.DECAY = 0.9999
    # use the same as MODEL.DEVICE when empty
    _C.MODEL_EMA.DEVICE = ""
    # When True, loading the ema weight to the model when eval_only=True in build_model()
    _C.MODEL_EMA.USE_EMA_WEIGHTS_FOR_EVAL_ONLY = True


def _remove_ddp(model):
    if isinstance(model, DistributedDataParallel):
        return model.module
    return model


def _model_and_state(model, state):
    model = _remove_ddp(model)
    if state is None:
        state = get_model_ema_state(model)
    return model, state


def may_build_model_ema(cfg, model):
    if not cfg.MODEL_EMA.ENABLED:
        return
    model = _remove_ddp(model)
    assert not hasattr(
        model, "ema_state"
    ), "Name `ema_state` is reserved for model ema."
    model.ema_state = EMAState()
    logger.info("Using Model EMA.")


def may_get_ema_checkpointer(cfg, model):
    if not cfg.MODEL_EMA.ENABLED:
        return {}
    model = _remove_ddp(model)
    return {"ema_state": model.ema_state}


def get_model_ema_state(model):
    model = _remove_ddp(model)
    assert hasattr(model, "ema_state")
    return model.ema_state


def apply_model_ema(model, state=None, save_current=False):
    model, state = _model_and_state(model, state)

    old_state = None
    if save_current:
        # save current model state
        old_state = EMAState.FromModel(model, state.device)
    state.apply_to(model)
    return old_state


@contextmanager
def apply_model_ema_and_restore(model, state=None):
    model, state = _model_and_state(model, state)

    with state.apply_and_restore(model) as old_state:
        yield old_state


class EMAHook(HookBase):
    def __init__(self, cfg, model):
        model = _remove_ddp(model)
        assert cfg.MODEL_EMA.ENABLED
        assert hasattr(
            model, "ema_state"
        ), "Call `may_build_model_ema` first to initilaize the model ema"
        self.model = model
        self.ema = model.ema_state
        self.device = cfg.MODEL_EMA.DEVICE or cfg.MODEL.DEVICE
        self.ema_updater = EMAUpdater(
            self.ema, decay=cfg.MODEL_EMA.DECAY, device=self.device
        )

    def before_train(self):
        if self.ema.has_inited():
            self.ema.to(self.device)
        else:
            self.ema_updater.init_state(self.model)

    def after_step(self):
        if not self.model.training:
            return
        self.ema_updater.update(self.model)
