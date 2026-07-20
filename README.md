# LUS Video Classification

A PyTorch framework for classifying Lung Ultrasound (LUS) video clips into four severity classes using a unified `Baseline` model that supports multiple backbones and temporal aggregation strategies.

---

## Overview

Each sample in the dataset is a sequence of ultrasound frames captured from a single patient-zone view. The task is 4-class severity classification:

| Class | Description |
|-------|-------------|
| 0 | Healthy (A-lines) |
| 1 | B-lines |
| 2 | Consolidations |
| 3 | B-lines + Consolidations |

The model encodes each frame independently with a pretrained image encoder, then aggregates the per-frame embeddings into a single video-level representation using a configurable temporal aggregator before classifying.

---

## Repository Structure

```
├── main.py                         # Training entry point — edit CFG here
├── models/
│   ├── model_baseline.py           # Baseline model: all backbone + aggregator combos
│   ├── image_encoder/
│   │   ├── hico_image_encoder.py
│   │   └── fpn.py
│   └── usfm_image_encoder/
│       ├── vision_transformer.py
│       └── load_pretrained.py
├── utils/
│   ├── core.py                     # Metrics, checkpointing, seeding, noise helpers
│   └── train.py                    # configure_mask_df, build_optimizer, build_scheduler
├── video_datasets/
│   └── dataset.py                  # GroupedVideoDataset, collate_videos, FixedMixStratifiedBatchSampler
└── testing/
    └── test_cv.py                  # Evaluation: all folds or single fold (--fold N)
```

---

## Dataset Structure

The training script expects the dataset laid out as follows:

```
<dataset_root_dir>/
├── Lung_Database_Frames/
│   └── <frames_path_per_video>/    # one folder per patient-zone clip
│       ├── frame_001.png
│       ├── frame_002.png
│       └── ...
└── removed_healthy_from_unhealthy_new/
    └── 5_fold/
        └── 4_Classes/
            ├── splits.csv                          # columns: Patient_ID, split (0–4)
            └── data_patient_zone_with_labels.csv   # columns: Patient_Zone_ID, frames_path, label
```

`splits.csv` assigns each patient to one of 5 folds (0–4). The `split` column is used to build train/val sets per fold.

`data_patient_zone_with_labels.csv` maps each patient-zone video to its folder path (relative to `frames_root`) and its class label (0–3).

### Optional: Mask Supervision

If using the mask-attention loss (`use_masks_loss.enabled = True`), you also need a masks CSV:

```
<dataset_root_dir>/masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv
```

Columns: `patient_zone_id`, `mask_path`, `valid`, `mask_number`

---

## Setup

### Requirements

```
torch
torchvision
timm
wandb
pandas
numpy
scikit-learn
tqdm
python-dotenv
Pillow
opencv-python
matplotlib
```

Install with:

```bash
pip install torch torchvision timm wandb pandas numpy scikit-learn tqdm python-dotenv Pillow opencv-python matplotlib
```

### Environment / `.env`

Create a `.env` file at the repo root to select your machine's paths:

```ini
# .env
MACHINE=machine108   # or HPC, or leave unset for default paths
```

Supported values for `MACHINE`:

| Value | `save_dir` | `dataset_root_dir` | `base_checkpoints_path` |
|-------|------------|--------------------|-------------------------|
| `HPC` | `/l/users/alya.almsouti/checkpoints` | `/l/users/alya.almsouti/` | `/l/users/alya.almsouti/` |
| `machine108` | `/home/alyaalmsouti/VideoWise/checkpoints` | `/home/alyaalmsouti/lungus_dataset/` | *(empty)* |
| *(default)* | `/data/alyaalmsouti/checkpoints` | `/data/alyaalmsouti/lungus_dataset/` | `/data/alyaalmsouti/` |

The `.env` file is excluded from version control via `.gitignore`.

### Backbone Checkpoints

Pretrained checkpoints for `hico` and `usfm` backbones must be downloaded separately and placed at the paths below (or overridden in `CFG["state_dict_path"]`):

| Backbone | Default path |
|----------|-------------|
| `hico` | `<base_checkpoints_path>/checkpoints/hico/best_model.pth` |
| `usfm` | `<base_checkpoints_path>/checkpoints/usfm/USFM_latest.pth` |

`resnet18` and `vit_small` / `vit_tiny` are downloaded automatically from torchvision / timm.

---

## Running Training

```bash
python main.py
```

All configuration lives in the `CFG` dict at the top of the file — edit it directly before running.

---

## Configuration Reference (`CFG`)

### WandB

| Key | Type | Description |
|-----|------|-------------|
| `use_wandb` | `bool` | Enable WandB logging |
| `project` | `str` | WandB project name |

### Model

| Key | Options | Description |
|-----|---------|-------------|
| `backbone` | `"hico"`, `"usfm"`, `"resnet18"`, `"vit_small"`, `"vit_tiny"` | Image encoder. `hico` = pretrained ResNet USCL; `usfm` = pretrained ViT; `resnet18` = ImageNet ResNet-18; `vit_small` / `vit_tiny` = pretrained via timm |
| `video_aggregator` | `"transformer"`, `"mean_pooling"`, `"weighted_pooling"`, `"majority_vote"` | How per-frame embeddings are combined. `transformer` adds a CLS token and self-attention; `mean_pooling` averages all frames; `weighted_pooling` learns a soft attention weight per frame; `majority_vote` classifies each frame individually |
| `embedding_dim` | `int` | Projection dimension after the backbone (default `512`) |

### Hierarchical Mode (optional)

```python
"hierarchical": None   # disabled (default)

# or enable:
"hierarchical": {"alpha_binary": 2, "alpha_subtype": 1}
```

When enabled, the model adds a binary head (healthy vs. unhealthy) and a subtype head (B-lines / Consolidations / Both). The total loss is `alpha_binary * loss_binary + alpha_subtype * loss_subtype`. The final 4-class prediction is assembled by combining both heads: healthy binary → class 0; unhealthy subtype → classes 1/2/3.

### Mask-Attention Loss (optional, ViT backbones only)

```python
"use_masks_loss": {
    "enabled": False,        # set True to activate
    "weight": 2.0,           # multiplier on the attention loss term
    "heads": (0, 1, 2),      # which ViT attention heads to supervise
    "block_index": 11,       # which ViT block to capture attention from
    "smoothing_eps": 0.1,    # label smoothing applied to the KL target
}
"mask_paths_csv_path": "<path to masks CSV>"
```

Requires `backbone` to be a ViT (`vit_small` or `vit_tiny`). Will raise `ValueError` otherwise. Skipped automatically when `video_aggregator` is `majority_vote`.

### Data

| Key | Default | Description |
|-----|---------|-------------|
| `splits_dir` | *(machine-specific)* | Directory containing `splits.csv` and `data_patient_zone_with_labels.csv` |
| `frames_root` | *(machine-specific)* | Root directory of per-video frame folders |
| `n_splits` | `5` | Number of cross-validation folds |
| `img_size` | `224` | Input image size (height = width) |
| `num_classes` | `4` | Number of output classes |
| `max_len` | `150` | Maximum frames per video; longer videos are subsampled via Gaussian-weighted sampling |
| `batch_size` | `2` | Batch size |
| `equal_batches` | `False` | Use `FixedMixStratifiedBatchSampler` to ensure equal class counts per batch |
| `target_per_epoch` | `200` | Samples per class per epoch (used when `equal_batches=True`) |

### Training

| Key | Default | Description |
|-----|---------|-------------|
| `device` | `"cuda:0"` | PyTorch device string |
| `epochs` | `100` | Max training epochs per fold |
| `learning_rate` | `1e-5` | Learning rate for head / temporal aggregator |
| `backbone_learning_rate` | `5e-6` | Learning rate for backbone (activated at `probing_epochs`) |
| `weight_decay` | `0.01` | AdamW weight decay |
| `probing_epochs` | `3` | Epochs to train with backbone frozen before partial fine-tuning |
| `patience` | `20` | Early stopping patience (epochs without val F1 improvement) |
| `label_smoothing` | `0.1` | CrossEntropyLoss label smoothing |
| `seed` | `42` | Global random seed |

### Resuming a Run

```python
"resume": "/path/to/checkpoints/<exp_name>",   # path to an existing experiment directory
"resume_run_id": "<wandb_run_id>",             # WandB run ID to resume logging into
```

The script will detect the latest completed fold under `resume` and continue from there.

---

## Outputs

All outputs are written to `<save_dir>/<exp_name>/`:

```
<save_dir>/<exp_name>/
├── config.json                    # Full CFG snapshot saved before training
├── final_metrics.json             # Mean ± std of val metrics across completed folds
├── final_metrics_train.json       # Same for train metrics
└── fold_0/
    ├── last.pt                    # Checkpoint from the last epoch
    ├── best.pt                    # Checkpoint from the best val F1 epoch
    ├── best_val_metrics.json      # Val metrics at the best epoch
    ├── corr_train_metrics.json    # Train metrics at the same epoch
    ├── val_confusion_matrix_norm.png
    └── train_confusion_matrix_norm.png
```

Metrics reported per epoch: `loss`, `loss_cls`, `balanced_acc`, `f1_macro`, `f1_weighted`, `confusion_matrix`, `confusion_matrix_norm`. When mask loss is enabled, `loss_mask` is also reported.

---

## Model Weights & Dataset

Pretrained model checkpoints and the dataset are hosted on Hugging Face. Add the links here once available:

- **Model checkpoints**: `https://huggingface.co/alyaalmsouti/LUS-classification/blob/main/README.md`
- **Dataset**: `https://huggingface.co/datasets/alyaalmsouti/Pleural-Line-Segmentation-Masks/tree/main`

Download the checkpoints and place them under your `save_dir` following the expected layout:

```
<save_dir>/
└── <exp_name>/
    ├── config.json
    ├── fold_0/
    │   └── best.pt
    ├── fold_1/
    │   └── best.pt
    ...
```

The dataset frames should be placed at `frames_root` and the split CSVs at `splits_dir` as described in the Dataset Structure section above.

---

## Evaluation

There is a single evaluation script — `testing/test_cv.py` — that handles both cross-fold and single-fold evaluation.

### Evaluate all 5 folds (cross-fold)

```bash
python testing/test_cv.py --exp_dir /path/to/checkpoints/<exp_name>
```

### Evaluate a single fold

```bash
python testing/test_cv.py --exp_dir /path/to/checkpoints/<exp_name> --fold 0
```

### Evaluate the train split instead of val

```bash
python testing/test_cv.py --exp_dir /path/to/checkpoints/<exp_name> --set train
```

### Override device

```bash
python testing/test_cv.py --exp_dir /path/to/checkpoints/<exp_name> --device cpu
```

The script reads `config.json` from the experiment directory automatically — no manual path editing needed. Outputs are written to `<exp_dir>/<set>_results/`:

```
<exp_name>/<set>_results/
├── fold_0/
│   ├── predictions_fold_0.csv      # per-sample patient_zone_id, label, prediction
│   ├── metrics.txt                 # accuracy, balanced-acc, F1, classification report
│   └── confusion_matrix_norm.png
├── summary.json                    # mean ± std across all evaluated folds
└── summary.csv
```

---

## Two-Phase Training Schedule

Training always starts with the backbone frozen (backbone LR = 0). After `probing_epochs` epochs the backbone is partially unfrozen:

- `hico`: unfreezes `l4`, `l5`, `lf`, `linear` layers
- `usfm` / ViT: unfreezes transformer blocks ≥ block 8
- `resnet18`: unfreezes all layers

The cosine LR scheduler is reinitialised at this point with `T_max = remaining_epochs`.
