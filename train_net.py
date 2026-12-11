import os

import torch

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.engine import default_argument_parser, default_setup, launch
from detectron2.utils.logger import setup_logger

from mdm.configs.defaults import add_diffusion_config
from mdm.data import register_datasets
from mdm.engine import TRAINER_REGISTRY
from mdm.engine.ema import add_model_ema_configs, may_get_ema_checkpointer
from mdm.modeling.meta_arch import *  # noqa: F403 (registers the models)

DEFAULT_MASTER_ADDR = "127.0.0.1"
FALLBACK_PORT = 59482
SLURM_PORT_OFFSET = 15000


class DetectionCheckpointerEMA(DetectionCheckpointer):
    def resume_or_load(self, path, *, resume=True):
        if resume and self.has_checkpoint():
            path = self.get_checkpoint_file()
        return self.load(path, checkpointables=None)  # None means load everything


def setup(args):
    cfg = get_cfg()
    add_diffusion_config(cfg)
    # EMA params
    add_model_ema_configs(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    register_datasets(cfg)
    default_setup(cfg, args)
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="LSDA")
    return cfg


def evaluate(cfg, trainer_cls, resume):
    model = trainer_cls.build_model(cfg)
    ema_checkpointables = may_get_ema_checkpointer(cfg, model)
    checkpointer_cls = DetectionCheckpointerEMA if cfg.MODEL_EMA.ENABLED else DetectionCheckpointer
    checkpointer = checkpointer_cls(model, save_dir=cfg.OUTPUT_DIR, **ema_checkpointables)
    checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume)
    return trainer_cls.do_test(cfg, model)


def main(args):
    cfg = setup(args)
    trainer_cls = TRAINER_REGISTRY.get(cfg.TRAINER.NAME)

    if args.eval_only:
        return evaluate(cfg, trainer_cls, resume=args.resume)

    trainer = trainer_cls(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


def _read_int_env(name, slurm_name, default):
    return int(os.environ.get(name, os.environ.get(slurm_name, default)))


def get_default_dist_url():
    master_addr = os.environ.get("MASTER_ADDR", DEFAULT_MASTER_ADDR)
    port = os.environ.get("MASTER_PORT")
    if port is None:
        job_id = os.environ.get("SLURM_JOB_ID")
        # use the last 4 numbers of the job id, and keep the port in the 10k+ range
        port = int(job_id[-4:]) + SLURM_PORT_OFFSET if job_id else FALLBACK_PORT
    return f"tcp://{master_addr}:{port}"


def parse_args(argv=None):
    parser = default_argument_parser()
    # None means it wasn't passed on the command line
    parser.set_defaults(num_machines=None, machine_rank=None, dist_url=None)
    args = parser.parse_args(argv)

    # each process started by torchrun or srun counts as one "machine" for `launch`
    if args.num_machines is None:
        args.num_machines = _read_int_env("WORLD_SIZE", "SLURM_STEP_NUM_TASKS", 1)
    if args.machine_rank is None:
        args.machine_rank = _read_int_env("RANK", "SLURM_PROCID", 0)
    if args.dist_url is None:
        args.dist_url = get_default_dist_url()
    return args


def assign_gpu(num_gpus):
    local_rank = _read_int_env("LOCAL_RANK", "SLURM_LOCALID", 0)
    if local_rank == 0:
        return
    if num_gpus > 1:
        raise ValueError(f"Use --num-gpus 1 with several processes per node, not {num_gpus}.")

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else [str(i) for i in range(torch.cuda.device_count())]
    # `launch` counts GPUs from 0 in every process, so pick this process's GPU here.
    # only one visible GPU means the scheduler already picked it for us
    if len(gpus) > 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus[local_rank]


if __name__ == "__main__":
    args = parse_args()
    assign_gpu(args.num_gpus)
    print(args)

    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )