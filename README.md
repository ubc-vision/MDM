# Modular Diffusion Models

This is the code for our paper "Modular Diffusion Models for Structured Visual Recognition"

## Installation
### Requirements
The following packages are required to run the code. 

```text
python==3.11.5
torch==2.5.1
torchvision==0.20.1
detectron2
numpy
scipy
h5py
```

### Install the repo
```bash
git clone https://github.com/ubc-vision/MDM.git
cd MDM
pip install -e .
```

Then compile the deformable attention CUDA op. It is the same op as in [MaskDINO](https://github.com/IDEA-Research/MaskDINO) and [Deformable-DETR](https://github.com/fundamentalvision/Deformable-DETR).
```bash
cd mdm/modeling/layers/ops
sh make.sh
```

## Dataset

The repo supports COCO and Visual Genome. Choose one with `DATASETS.TYPE` (`"MSCOCO"` or `"VISUAL GENOME"`).

### COCO

We use the 2017 COCO train/val split. Download the 2017 train and val images and the 2017 train/val annotations from the [COCO website](https://cocodataset.org/#download). You should end up with:

```text
MSCOCO/
├── train2017/                  # training images
├── val2017/                    # validation images
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

Then set the paths in your config:

```yaml
DATASETS:
  TYPE: "MSCOCO"
  MSCOCO:
    DATAROOT: /path/to/MSCOCO/
    ANNOTATIONS: /path/to/MSCOCO/annotations/   # must end with "/"
```

### Visual Genome

We use the filtered Visual Genome data that is widely used in the scene graph community. Follow the dataset instructions of the [Scene-Graph-Benchmark.pytorch](https://github.com/KaihuaTang/Scene-Graph-Benchmark.pytorch/blob/master/DATASET.md) repository (the code of "Unbiased Scene Graph Generation from Biased Training"). You should end up with:

```text
VG/
├── VG_100K/                       # images
├── VG_100K_2/                     # images
├── VG-SGG-with-attri.h5
├── VG-SGG-dicts-with-attri.json   # also in the same repository, see its datasets/vg folder
└── image_data.json                # also in the same repository, see its datasets/vg folder
```

Then set the paths in your config:

```yaml
DATASETS:
  TYPE: "VISUAL GENOME"
  VISUAL_GENOME:
    IMAGES: /path/to/VG/VG_100K/
    MAPPING_DICTIONARY: /path/to/VG/VG-SGG-dicts-with-attri.json
    VG_ATTRIBUTE_H5: /path/to/VG/VG-SGG-with-attri.h5
    IMAGE_DATA: /path/to/VG/image_data.json
    ZERO_SHOT_TRIPLETS: /path/to/MDM/mdm/evaluation/datasets/vg/zeroshot_triplet.pytorch
```

## Configuration
This codebase has implementation for object detection, instance segmentation, and scene graph generation diffusion-based models. 
The model is assembled from registered components, and the config keys in the table below choose which ones are used. The ready-made configs in `configs/` already set all of them, so you only need the table when you write your own config.

| Task | `MODEL.META_ARCHITECTURE` | `MODEL.DECODER.NAME` | `MODEL.LOSS.NAME` | `MODEL.LOSS.MATCHER` | `DATASETS.MAPPER` |
|---|---|---|---|---|---|
| Object detection | `DetectionDiffusionModel` | `DetectionDiffusionDecoder` | `DiffusionCriterion` | `HungarianMatcher` | `COCODatasetMapper` |
| Instance segmentation | `SegmentationDiffusionModel` | `SegmentationDiffusionDecoder` | `DiffusionCriterion` | `HungarianMatcher` | `COCODatasetMapper` |
| Scene graph generation | `SceneGraphDiffusion` | `SceneGraphDiffusionDecoder` | `SceneGraphDiffusionCriterion` | `SGHungarianMatcher` | `SGDatasetMapperM2F` |

The ready-made config for each task:

| Config | Task |
|---|---|
| `COCO-detection-R50.yaml` | Object detection on COCO |
| `COCO-segmentation-R50.yaml` | Instance segmentation on COCO |
| `VG-detection-R101.yaml` | Object detection on Visual Genome (pretraining for scene graphs) |
| `VG-scenegraph-R101.yaml` | Scene graph generation on Visual Genome |

## Training
Train a model with:

```bash
python train_net.py --resume --config-file configs/<config>.yaml --num-gpus <num_gpus> OUTPUT_DIR <output_dir>
```
Any config value can be overridden by adding `KEY VALUE` pairs at the end of the command. The available keys are listed in the [detectron2 config reference](https://detectron2.readthedocs.io/en/latest/modules/config.html) and in `mdm/configs/defaults.py`.

## Evaluation

Evaluate a trained model with `--eval-only`, using the same config as for training:

```bash
python train_net.py --eval-only --config-file configs/<config>.yaml --num-gpus <num_gpus> MODEL.WEIGHTS <path/to/model.pth>
```

The evaluated data is `DATASETS.TEST`. The configs use `coco_val_2017` for COCO and `VG_val` for Visual Genome, which is the validation set held out from the training split. For the Visual Genome test split, add `DATASETS.TEST "('VG_test',)"`:

```bash
python train_net.py --eval-only --config-file configs/VG-scenegraph-R101.yaml --num-gpus 4 MODEL.WEIGHTS <path/to/model.pth> DATASETS.TEST "('VG_test',)" OUTPUT_DIR <output_dir>
```
### Diffusion steps at inference

Each stage samples for a number of steps that you choose at inference. It does not affect training, so one trained model can be evaluated with different step counts. The same keys apply to the periodic evaluation during training.

| Key | Stage | Default |
|---|---|---|
| `MODEL.DIFFUSION.PARAMETERS.BOX.SAMPLE_STEP` | boxes | 1 |
| `MODEL.DIFFUSION.PARAMETERS.LABEL.SAMPLE_STEP` | labels | 1 |
| `MODEL.DIFFUSION.PARAMETERS.MASK.SAMPLE_STEP` | masks (segmentation only) | 1 |

For example, to evaluate with `4` box steps, `1` label step, and `2` mask steps:

```bash
python train_net.py --eval-only --config-file configs/COCO-segmentation-R50.yaml --num-gpus <num_gpus> MODEL.WEIGHTS <path/to/model.pth> MODEL.DIFFUSION.PARAMETERS.BOX.SAMPLE_STEP 4 MODEL.DIFFUSION.PARAMETERS.LABEL.SAMPLE_STEP 1 MODEL.DIFFUSION.PARAMETERS.MASK.SAMPLE_STEP 2
```
Note that setting `LABEL.SAMPLE_STEP` or `MASK.SAMPLE_STEP` to `0` skips that stage.
