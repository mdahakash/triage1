import os
import math
import argparse
import numpy as np
import torch

# ── Seed ──────────────────────────────────────────────────────────────────────
SEED = 12

# ── Class definitions ─────────────────────────────────────────────────────────
NUM_CLASSES = 3
CLASSES     = ['NORMAL', 'DRUSEN', 'CNV']
CLASS2IDX   = {c: i for i, c in enumerate(CLASSES)}
IDX2CLASS   = {i: c for c, i in CLASS2IDX.items()}
NORMAL_IDX  = CLASS2IDX['NORMAL']
DRUSEN_IDX  = CLASS2IDX['DRUSEN']
CNV_IDX     = CLASS2IDX['CNV']

IMG_SIZE = 224

# ── Batch & Worker Configuration ─────────────────────────────────────────────
BATCH_SIZE_LABELED = 8
MU                  = 2
NUM_WORKERS         = 4

# ── Split Ratios ──────────────────────────────────────────────────────────────
TRAIN_RATIO       = 0.20
VAL_HELDOUT_RATIO = 0.15
CALIB_RATIO       = 0.70

THRESHOLD = 0.95

# ── CAPT Balance Term Settings ───────────────────────────────────────────────
USE_CAPT = True
TAU_0 = 0.95
ALPHA = 0.05
TAU_MIN = 0.90
TAU_MAX = 0.98
CLASS_EMA_MOMENTUM = 0.999
EMA_DECAY = 0.999

VAL_SELECT_AUC_WEIGHT = 0.7

TOTAL_STEPS = 1024 * 10
EVAL_STEP   = 1024
NUM_EPOCHS  = TOTAL_STEPS // EVAL_STEP

OPT_LR       = 0.005
OPT_MOM      = 0.9
OPT_WD       = 0.001
OPT_NESTEROV = True

SCHED_WARMUP_STEPS = 0
SCHED_NUM_CYCLES   = 7. / 16.

# ── Idea 1 — Hierarchical Risk-Controlled Conformal Pseudo-Labeling ───────────
USE_HIER_CONFORMAL = True

# Matrix layout: [true_class][predicted_class]
# NORMAL true -> [0, 1, 1]
# DRUSEN true -> [2, 0, 1]
# CNV    true -> [5, 2, 0]
CLINICAL_RISK_MATRIX_NP = np.array([
    [0., 1., 1.],
    [2., 0., 1.],
    [5., 2., 0.],
], dtype=np.float32)

RISK_BUDGET             = 0.34
CRC_DELTA               = 0.10
CRC_LAMBDA_GRID         = np.linspace(0.05, 3.0, 301)
CRC_MIN_FINE_CONF       = 0.80
PARTIAL_MIN_BINARY_CONF = 0.90

COVERAGE_TARGET = 0.60
DUAL_LR         = 0.01
DUAL_MU_MAX     = 2.0

# ── Graph Contrastive & Smoothing Settings ───────────────────────────────────
USE_GRAPH_SMOOTHING    = True
USE_SOFT_PSEUDO_LABELS = True
GRAPH_LOW_DIM          = 64
GRAPH_QUEUE            = 1024
GRAPH_QUEUE_WARMUP     = 1024
GRAPH_ALPHA            = 1.0
GRAPH_T                = 0.2
GRAPH_CONTRAST_TH      = 0.8
LAMBDA_C               = 0.0
LAMBDA_U               = 1.0

# ── Idea 3 — VISTA-OCT: Volume-Informed Scan Teacher ─────────────────────────
USE_VOLUME_TEACHER         = True
WINDOW                     = 5
VOLUME_TRANSFORMER_LAYERS  = 2
VOLUME_TRANSFORMER_HEADS   = 4
VOLUME_TRANSFORMER_DROPOUT = 0.1

RUN_NAME = 'CR_HC_VISTA_CAPT_noor'

# ── Default Dataset Paths ─────────────────────────────────────────────────────
DEFAULT_KAGGLE_CSV = ('/kaggle/input/datasets/ashrafulhossenakash/labeled-retinal-oct-dataset/'
                      'Labeled Retinal Optical Coherence Tomography Dataset for Classification '
                      'of Normal, Drusen, and CNV Cases/data_information.csv')
DEFAULT_KAGGLE_IMG = ('/kaggle/input/datasets/ashrafulhossenakash/labeled-retinal-oct-dataset/'
                      'Labeled Retinal Optical Coherence Tomography Dataset for Classification '
                      'of Normal, Drusen, and CNV Cases/NEH_UT_2021RetinalOCTDataset/'
                      'NEH_UT_2021RetinalOCTDataset')

DEFAULT_LOCAL_ROOT = r'g:\Research\Thesis_OCT_SSL\Datasets\Noor Eye Hospital\Labeled Retinal Optical Coherence Tomography Dataset for Classification of Normal, Drusen, and CNV Cases'
DEFAULT_LOCAL_CSV  = os.path.join(DEFAULT_LOCAL_ROOT, 'data_information.csv')
DEFAULT_LOCAL_IMG  = DEFAULT_LOCAL_ROOT


def get_clinical_risk_matrix(device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.tensor(CLINICAL_RISK_MATRIX_NP, device=device)


def parse_args():
    parser = argparse.ArgumentParser(description='TRIAGE: Hierarchical Risk-Controlled Conformal Pseudo-Labeling + Volume-Aware Dual-Teacher Gating for OCT SSL')
    parser.add_argument('--run-name', type=str, default=RUN_NAME, help='Run identity name')
    parser.add_argument('--csv-path', type=str, default=None, help='Path to data_information.csv')
    parser.add_argument('--img-root', type=str, default=None, help='Path to dataset image directory')
    parser.add_argument('--local-mode', action='store_true', help='Use default local dataset path instead of Kaggle path')
    parser.add_argument('--output-dir', type=str, default='./outputs', help='Directory to save outputs and checkpoints')
    parser.add_argument('--seed', type=int, default=SEED, help='Random seed')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE_LABELED, help='Labeled batch size')
    parser.add_argument('--mu', type=int, default=MU, help='Unlabeled batch multiplier ratio')
    parser.add_argument('--lr', type=float, default=OPT_LR, help='Learning rate')
    parser.add_argument('--total-steps', type=int, default=TOTAL_STEPS, help='Total training steps')
    parser.add_argument('--eval-step', type=int, default=EVAL_STEP, help='Evaluation frequency in steps')
    parser.add_argument('--train-ratio', type=float, default=TRAIN_RATIO, help='Fraction of train pool that is labeled')
    parser.add_argument('--risk-budget', type=float, default=RISK_BUDGET, help='CRC clinical risk budget')
    parser.add_argument('--crc-delta', type=float, default=CRC_DELTA, help='CRC confidence level delta')
    parser.add_argument('--window', type=int, default=WINDOW, help='B-scan volume window size')
    
    # Ablation toggles
    parser.add_argument('--no-hier-conformal', action='store_true', help='Disable Idea 1 (Hierarchical Conformal Risk Control)')
    parser.add_argument('--no-volume-teacher', action='store_true', help='Disable Idea 3 (VISTA Volume Teacher)')
    parser.add_argument('--no-capt', action='store_true', help='Disable Direction 0 (CAPT balance-adaptive thresholds)')
    parser.add_argument('--no-graph-smoothing', action='store_true', help='Disable graph-smoothed pseudo-labels')
    
    args = parser.parse_args()
    return args
