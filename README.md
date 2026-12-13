# Risk-Controlled Pseudo-Label Admission for Annotation-Efficient Semi-Supervised Retinal Optical Coherence Tomography Classification

[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.0-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation (**TRIAGE**) of the manuscript submitted to *Scientific Reports* (under review) for clinical-risk-controlled semi-supervised three-class Age-related Macular Degeneration (AMD) staging in Optical Coherence Tomography (OCT) B-scans (`NORMAL`, `DRUSEN`, `CNV`).

**Authors:** Md Ashraful Hossen Akash<sup>1,2</sup>, Shyla Afroge<sup>1</sup>, Abdullah Al Mamun<sup>1</sup>, Md. Kishor Morol<sup>2,3</sup>, and Tze Hui Liew<sup>4,5,&#42;</sup>

<sup>1</sup> Department of Computer Science & Engineering, Rajshahi University of Engineering & Technology (RUET), Rajshahi, 6204, Bangladesh.  
<sup>2</sup> Elite Research Lab LLC, New York, NY, 11432, USA.  
<sup>3</sup> Department of Computer Science, Cornell University, Ithaca, NY, 14853, USA.  
<sup>4</sup> Faculty of Information Science and Technology, Multimedia University, Melaka, 75450, Malaysia.  
<sup>5</sup> Centre for Intelligent Cloud Computing (CICC), Faculty of Information Science and Technology, Multimedia University, Melaka, 75450, Malaysia.  
<sup>&#42;</sup> Corresponding author.

---

## Overview

In semi-supervised retinal OCT screening, conventional confidence-thresholded pseudo-labeling treats all misclassifications symmetrically and operates solely on isolated 2D B-scans. **TRIAGE** addresses both limitations by integrating hierarchical risk-controlled conformal pseudo-labeling with 3D volumetric sequence context:

1. **Hierarchical Classification & Clinical Risk Matrix**
   - Decomposes 3-class prediction into a binary screening head (`NORMAL` vs. `ABNORMAL`) and a conditional fine-grading head (`DRUSEN` vs. `CNV`), producing flat probabilities:
     $$p(\text{NORMAL}) = p_{\text{bin}}(\text{NORMAL}), \quad p(\text{DRUSEN}) = p_{\text{bin}}(\text{ABNORMAL}) \cdot p_{\text{fine}}(\text{DRUSEN}), \quad p(\text{CNV}) = p_{\text{bin}}(\text{ABNORMAL}) \cdot p_{\text{fine}}(\text{CNV})$$
   - Evaluates candidate label admission using expected clinical harm $r(c \mid x) = \sum_{y} R[y, c]\, p(y \mid x)$ under an asymmetric risk matrix $R$:

   | True Class \ Predicted Class | `NORMAL` | `DRUSEN` | `CNV` |
   | :--- | :---: | :---: | :---: |
   | **`NORMAL`** | 0 | 1 | 1 |
   | **`DRUSEN`** | 2 | 0 | 1 |
   | **`CNV`** | 5 | 2 | 0 |

2. **Patient-Grouped Conformal Risk Control & Partial Pseudo-Labeling**
   - Calibrates the risk admission threshold $\hat{\lambda}$ on a patient-disjoint calibration cohort via **Conformal Risk Control (CRC)** using the tighter of Hoeffding and empirical Bernstein upper confidence bounds over per-patient under-grading means (`risk_budget = 0.34`, `delta = 0.10` by default).
   - **Coarse Partial Fallback**: When a sample satisfies the coarse abnormal risk bound and `p_bin(ABNORMAL) >= 0.90` but lacks fine-grained certainty (`max(p_fine) < 0.80`), TRIAGE admits a coarse `ABNORMAL` pseudo-label supervised by $-\log(p_{\text{DRUSEN}} + p_{\text{CNV}})$ instead of discarding the scan or forcing an uncertain fine label.
   - **Primal-Dual Coverage Regulation**: Adjusts the effective risk threshold $\lambda_{\text{eff}} = \hat{\lambda}(1 + \mu)$ via projected gradient ascent on dual variable $\mu \in [0, 2.0]$ toward a target pseudo-label coverage (`COVERAGE_TARGET = 0.60`).

3. **VISTA-OCT: Volume-Informed Scan Teacher**
   - Reconstructs volumetric sequences (`Patient ID + Eye + Class`, ordered by `B-scan`) and aggregates neighboring B-scans within a symmetric local window (`WINDOW = 5` by default) using a 2-layer, 4-head Transformer (`VolumeContextEncoder`).
   - **Dual-Teacher Agreement Gate**: Unlabeled pseudo-labels are admitted only when the single-scan teacher and the volume-context teacher agree at the binary level and (when both predict `ABNORMAL`) at the fine-pathology level.
   - **Risk-Sensitive Volume Pooling**: Aggregates scan-level predictions into volume-level decisions via inverse-risk weighted log-probability pooling to prevent focal pathologies from being diluted by normal adjacent B-scans.

4. **Class-Adaptive Thresholding (CAPT) & Memory-Bank Support**
   - Dynamically adapts per-class confidence thresholds $\tau_c \in [0.90, 0.98]$ using an exponential moving average of predicted class frequencies, alongside a projection-head FIFO `MemoryBank` for embedding-space pseudo-label smoothing.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| [`main.py`](main.py) | End-to-end CLI entry point for data splitting, training, and evaluation |
| [`config.py`](config.py) | Hyperparameters, clinical risk matrix, default dataset paths, and CLI argument parser |
| [`dataset.py`](dataset.py) | Patient-disjoint `GroupShuffleSplit` pipeline, RandAugment, volume indexing, and PyTorch datasets |
| [`models.py`](models.py) | `HierEffNetWithProj` (EfficientNet-B0 + hierarchical & projection heads), `VolumeContextEncoder`, and `ModelEMA` |
| [`conformal.py`](conformal.py) | Patient-grouped CRC search, hierarchical admission rule, dual controller, and `MemoryBank` |
| [`volume_teacher.py`](volume_teacher.py) | Dual-teacher agreement gating and inverse-risk volume pooling |
| [`train.py`](train.py) | Combined semi-supervised training loop, periodic CRC recalibration, and checkpointing |
| [`evaluate.py`](evaluate.py) | Scan-level and volume-level evaluation, Under-Grading Rate (UGR), JSON reporting, and confusion matrix plotting |
| [`requirements.txt`](requirements.txt) | Python package dependencies |
| [`LICENSE`](LICENSE) | MIT License |
| [`.gitignore`](.gitignore) | Git exclusion rules for caches, checkpoints, and outputs |

---

## Installation

### Prerequisites
- Python >= 3.9
- PyTorch >= 2.0.0 and torchvision >= 0.15.0
- CUDA-capable GPU (recommended)

### Setup
```bash
git clone https://github.com/mdahakash/triage1.git
cd triage1
pip install -r requirements.txt
```

---

## Dataset Preparation

The codebase is configured for the **Noor Eye Hospital (NEH) Labeled Retinal OCT Dataset** (16,822 B-scans across 161 patients and 554 volumes in classes `NORMAL`, `DRUSEN`, and `CNV`).

### Expected Directory Layout
```text
<DATASET_ROOT>/
├── data_information.csv
└── NEH_UT_2021RetinalOCTDataset/
    ├── NORMAL/
    ├── DRUSEN/
    └── CNV/
```

The metadata CSV (`data_information.csv`) is expected to contain the columns `Label`, `Directory`, `Patient ID`, `Eye`, `Class`, and `B-scan`.

### Patient-Disjoint Splitting Protocol
[`dataset.py`](dataset.py) enforces strict patient-level separation (verified with pairwise assertions) using nested `GroupShuffleSplit` partitions:
1. **Test split**: 20% of patients held out for final evaluation.
2. **Validation & Calibration pool**: 15% of the remaining patients, split 30% into validation (`val`) and 70% into conformal calibration (`calib`).
3. **Training pool**: Remaining patients split by `--train-ratio` (default `0.20`) into labeled (`labeled`) and unlabeled (`unlabeled`) cohorts.

---

## Usage & Reproduction

### 1. Train and Evaluate the Full Model (`CR-HC-VISTA-CAPT`)

Specify your dataset paths explicitly via `--csv-path` and `--img-root`:

```bash
python main.py \
  --run-name CR_HC_VISTA_CAPT_full \
  --csv-path /path/to/data_information.csv \
  --img-root /path/to/dataset_image_root \
  --output-dir ./outputs
```

> **Note:** Default Kaggle paths are pre-configured in [`config.py`](config.py). For local environments configured via `DEFAULT_LOCAL_ROOT` in `config.py`, you may pass `--local-mode` instead of `--csv-path` and `--img-root`.

### 2. Ablation Experiments

Individual methodological components can be disabled from the command line to reproduce ablation variants:

| Variant | Description | Command |
| :--- | :--- | :--- |
| **CR-HC-VISTA-CAPT** | Full TRIAGE framework (default) | `python main.py --run-name CR_HC_VISTA_CAPT_full --csv-path <CSV> --img-root <IMG>` |
| **HC-CAPT** | Hierarchical CRC + CAPT without volume teacher | `python main.py --run-name ablation_hc_capt --no-volume-teacher --csv-path <CSV> --img-root <IMG>` |
| **VISTA-CAPT** | Volume teacher + CAPT without hierarchical CRC | `python main.py --run-name ablation_vista_capt --no-hier-conformal --csv-path <CSV> --img-root <IMG>` |
| **CAPT (Baseline)** | Adaptive confidence thresholding only | `python main.py --run-name ablation_capt_only --no-hier-conformal --no-volume-teacher --csv-path <CSV> --img-root <IMG>` |

Additional ablation flags: `--no-capt` (reverts to fixed threshold `0.95`) and `--no-graph-smoothing` (disables memory-bank graph smoothing / multi-view strong branch).

### 3. Key Command-Line Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--run-name` | `CR_HC_VISTA_CAPT_noor` | Identifier prefix for saved checkpoints, metrics, and figures |
| `--csv-path` | `None` | Path to `data_information.csv` |
| `--img-root` | `None` | Root directory used to resolve `Directory` entries in `data_information.csv` |
| `--local-mode` | `False` | Use `DEFAULT_LOCAL_ROOT` defined in `config.py` |
| `--output-dir` | `./outputs` | Output directory for checkpoints, JSON metrics, and plots |
| `--seed` | `12` | Random seed for splits and training |
| `--batch-size` | `8` | Labeled mini-batch size (unlabeled batch size is `batch_size * mu`) |
| `--mu` | `2` | Unlabeled-to-labeled batch ratio |
| `--total-steps` | `10240` | Total optimization steps |
| `--eval-step` | `1024` | Validation and CRC recalibration interval (in steps) |
| `--train-ratio` | `0.20` | Fraction of training-pool patients assigned to the labeled split |
| `--risk-budget` | `0.34` | Upper confidence bound target for Conformal Risk Control |
| `--crc-delta` | `0.10` | Significance level $\delta$ for CRC finite-sample bounds |
| `--window` | `5` | Number of neighboring B-scans in the VISTA-OCT context window (odd integer) |

*(Additional optimization and graph hyperparameters such as `OPT_LR`, `EMA_DECAY`, `GRAPH_QUEUE`, and `CLINICAL_RISK_MATRIX_NP` can be inspected and modified in [`config.py`](config.py).)*

---

## Evaluation & Output Artifacts

At completion, `main.py` loads the best validation checkpoint (selected by `0.7 * val_auc + 0.3 * val_acc`) and evaluates the EMA teacher across both **scan-level** and **volume-level** criteria:

- **Standard Classification Metrics**: Accuracy, Macro Precision, Macro Recall, Macro F1, per-class F1, and One-vs-Rest AUC-ROC (Macro and Weighted).
- **Clinical Safety Metrics**:
  - **Under-Grading Rate (UGR)**: Combined proportion of diseased scans (`DRUSEN` or `CNV`) misclassified as `NORMAL`, reported alongside per-class `drusen_missed_as_normal` and `cnv_missed_as_normal`.
  - **Partial Label Rate & Coverage**: Proportion of admitted predictions falling back to coarse `ABNORMAL` and overall admission coverage at $\hat{\lambda}$.
- **Volume-Level Metrics**: Risk-sensitive inverse-cost volume-pooled accuracy, precision, recall, F1, and AUC across all 3D test volumes.

The following artifacts are written to `--output-dir`:
- `<run_name>_best.pt` — Best model, volume encoder, and EMA state dictionaries with calibrated $\hat{\lambda}$.
- `<run_name>_metrics.json` — Structured JSON report of scan-level, clinical-risk, and volume-level metrics.
- `<run_name>_confusion_matrix.png` — Confusion matrix visualization (200 DPI).

---

## Citation

If you find this code useful in your research, please consider citing our paper:

```bibtex
@article{akash2027triage,
  title   = {Risk-controlled pseudo-label admission for annotation-efficient semi-supervised retinal optical coherence tomography classification},
  author  = {Akash, Md Ashraful Hossen and Afroge, Shyla and Al Mamun, Abdullah and Morol, Md. Kishor and Liew, Tze Hui},
  journal = {Scientific Reports},
  year    = {2027},
  note    = {Under review. Code available at: https://github.com/mdahakash/triage1}
}
```

*(Manuscript under review at Scientific Reports; DOI and publication metadata will be updated upon acceptance.)*

---

## Acknowledgments

The conformal risk calibration module builds upon [Conformal Risk Control](https://arxiv.org/abs/2208.02814) (Angelopoulos et al., ICLR 2024). Dataset configuration targets the Noor Eye Hospital (NEH) Retinal OCT dataset.

## License

This project is released under the [MIT License](LICENSE).
