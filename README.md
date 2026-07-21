# Hierarchy-Aware and Anatomy-Guided LUS Video Classification

Official PyTorch implementation of **“Hierarchy-Aware and Anatomy-Guided Learning for Lung Ultrasound Video Classification.”**

The repository supports four-class lung ultrasound video classification using a ViT frame encoder, transformer-based temporal aggregation, hierarchy-aware objectives, and optional pleural-line mask supervision.

> **Research use only.** The models are not medical devices and must not be used for clinical diagnosis without further validation.

## Links

- Paper: https://arxiv.org/abs/2607.17551
- Model collection: https://huggingface.co/alyaalmsouti/LUS-classification
- Pleural-line mask dataset: https://huggingface.co/datasets/alyaalmsouti/Pleural-Line-Segmentation-Masks

## Classes

| Label | Class |
|---:|---|
| `0` | Healthy / A-lines |
| `1` | B-lines |
| `2` | Consolidations |
| `3` | B-lines + consolidations |

## Model Variants

| Variant | Mask supervision | Macro-F1 |
|---|---|---:|
| ViT-Small + Transformer baseline | None | 62.8 |
| Block 7, 3 heads | Code index 7, corresponding to Block 8 in the paper | **65.7** |
| Block 11, 3 heads | Code index 11, corresponding to Block 12 in the paper | 65.2 |
| Block 11, 6 heads | Code index 11, corresponding to Block 12 in the paper | 62.8 |

Values are mean percentages across five patient-level folds. See the paper for complete results and statistical analysis.

## Installation

```bash
git clone https://github.com/Alya-Almsouti/LUS-video-classification.git
cd LUS-video-classification

python -m venv .venv
source .venv/bin/activate
pip install torch torchvision timm wandb pandas numpy scikit-learn \
    tqdm python-dotenv Pillow opencv-python matplotlib
```

## Data

The training data contain ultrasound frames and pleural-line masks. The frames originate from the open-access Stanford LUS dataset and are included in pre-extracted form to avoid repeating video preprocessing.

Typical structure:

```text
<dataset_root>/
├── <patient_id>/
│   └── <zone_id>/
│       ├── frame files
│       └── masks/
│           └── masks/
│               └── mask files
├── split.csv
├── data_patient_zone_with_labels.csv
└── masks_info.csv
```

Required CSV files:

- `split.csv`: `patientid`, `split`; defines patient-level cross-validation folds.
- `data_patient_zone_with_labels.csv`: `Patient_Zone_ID`, `label`, `frames_path`; `frames_path` is relative to the dataset root and supports nested folders.
- `masks_info.csv`: `patient_zone_id`, `valid`, `mask_path`, `annotator`; `annotator = -1` indicates a U-Net-generated mask that was reviewed and validated, while `0` to `3` indicate human annotators.

See the dataset card for complete provenance and usage details.

## Training

Set the dataset paths and experiment options in `main.py`, then run:

```bash
python main.py
```

Mask supervision is configured in `CFG["use_masks_loss"]`:

```python
"use_masks_loss": {
    "enabled": True,
    "weight": 2.0,
    "heads": (0, 1, 2),
    "block_index": 7,
    "smoothing_eps": 0.1,
}
```

The code uses zero-based block indices: `7` corresponds to Block 8 in the paper, and `11` corresponds to Block 12.

## Evaluation

Evaluate all folds:

```bash
python testing/test_cv.py --exp_dir /path/to/experiment
```

Evaluate a single fold:

```bash
python testing/test_cv.py --exp_dir /path/to/experiment --fold 0
```

## Repository Structure

```text
├── main.py                 # Training and configuration
├── main_baselines_final.py # Baseline experiments
├── models/                 # Frame encoders and temporal models
├── video_datasets/         # Dataset and sampling code
├── utils/                  # Training, metrics, and checkpoints
└── testing/test_cv.py      # Cross-validation evaluation
```

## Limitations

The models were evaluated retrospectively on a limited dataset. Performance may vary across institutions, devices, operators, acquisition protocols, and patient populations. Attention maps are explanatory aids and should not be interpreted as causal clinical evidence.

## Citation

```bibtex
@article{almsouti2026hierarchy,
  title={Hierarchy-Aware and Anatomy-Guided Learning for Lung Ultrasound Video Classification},
  author={Almsouti, Alya and Mecharbat, Lotfi and Aboukhater, Noha and Alabrach, Yousef and Anwar, Siddiq and Kumar, Andre and Almakky, Ibrahim and Yaqub, Mohammad},
  journal={arXiv preprint arXiv:2607.17551},
  year={2026}
}
```

When using the data, also cite the original Stanford LUS dataset:

```bibtex
@article{kumar2025lungdatabase,
  title={Creation of an Open-Access Lung Ultrasound Image Database For Deep Learning and Neural Network Applications},
  author={Kumar, Andre and Nandakishore, Pawan and Gordon, Alexandra June and Baum, Evan and Madhok, Jai and Duanmu, Youyou and Kugler, John},
  journal={medRxiv},
  year={2025},
  doi={10.1101/2025.05.09.25327337},
  url={https://www.medrxiv.org/content/10.1101/2025.05.09.25327337v1},
  note={Preprint (not peer-reviewed)}
}
```

## License

Add the selected software license for this repository. Dataset files and pretrained components may have separate terms.
