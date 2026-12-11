import os

import torch
from detectron2.engine import hooks, HookBase
from detectron2.utils import comm

BEST_MODEL_NAME = "best_model_final"
# checkpointer.save() adds ".pth" to the name
BEST_MODEL_FILE = BEST_MODEL_NAME + ".pth"


def load_best_ap(path):
    print("Loading: ", path)
    best_ap = 0.0
    if os.path.isfile(path):
        best_model = torch.load(path, map_location=torch.device("cpu"))
        print("Model Loaded: ", path)
        if "SGMeanRecall@100" in best_model:
            best_ap = best_model["SGMeanRecall@100"]
        else:
            best_ap = best_model["AP50"]
    print("BEST AP: ", best_ap)
    return best_ap


def pick_ap(results):
    if "SG" in results and "SGMeanRecall@100" in (results["SG"] or {}):
        return "SGMeanRecall@100", results["SG"]["SGMeanRecall@100"]
    return "AP50", results["bbox"]["AP50"]


class PeriodicCheckpointerWithEval(HookBase):
    def __init__(self, eval_period, eval_function, checkpointer, checkpoint_period, max_to_keep=5):
        self.results = None

        def eval_and_keep_results():
            self.results = eval_function()
            return self.results

        self.eval = hooks.EvalHook(eval_period, eval_and_keep_results)
        self.checkpointer = hooks.PeriodicCheckpointer(
            checkpointer, checkpoint_period, max_to_keep=max_to_keep
        )
        # only the main process saves the best model, so only it needs the best ap
        best_model_path = os.path.join(checkpointer.save_dir, BEST_MODEL_FILE)
        self.best_ap = load_best_ap(best_model_path) if comm.is_main_process() else 0.0

    def before_train(self):
        self.max_iter = self.trainer.max_iter
        self.checkpointer.max_iter = self.trainer.max_iter
        self.eval.trainer = self.trainer

    def _do_eval(self):
        self.eval._do_eval()
        return self.results

    def _should_eval(self, next_iter):
        is_final = next_iter == self.trainer.max_iter
        period = self.eval._period
        return is_final or (period > 0 and next_iter % period == 0)

    def _save_if_best(self, results):
        print(results)
        name, ap = pick_ap(results)
        if ap > self.best_ap:
            self.checkpointer.checkpointer.save(
                BEST_MODEL_NAME, iteration=self.trainer.iter, **{name: ap}
            )
            self.best_ap = ap

    def after_step(self):
        next_iter = self.trainer.iter + 1
        if self._should_eval(next_iter):
            results = self._do_eval()
            if comm.is_main_process():
                self._save_if_best(results)
        if comm.is_main_process():
            self.checkpointer.step(self.trainer.iter)
        comm.synchronize()

    def after_train(self):
        del self.eval._func
