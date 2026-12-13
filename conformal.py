import math
import numpy as np
import torch
import torch.nn.functional as F

from config import (
    CLASSES, NUM_CLASSES, NORMAL_IDX, DRUSEN_IDX, CNV_IDX,
    get_clinical_risk_matrix, CRC_LAMBDA_GRID, CRC_DELTA, RISK_BUDGET,
    CRC_MIN_FINE_CONF, PARTIAL_MIN_BINARY_CONF, COVERAGE_TARGET, DUAL_LR, DUAL_MU_MAX,
    GRAPH_QUEUE, GRAPH_LOW_DIM
)

# Global module state for dual relaxation variable mu
dual_mu = 0.0


def crc_ucb_floor(n_patients, delta=CRC_DELTA):
    """Smallest UCB the CRC search can return for a given calibration set size."""
    hoeffding = math.sqrt(math.log(1.0 / delta) / (2.0 * n_patients))
    bernstein = 3.0 * math.log(2.0 / delta) / max(n_patients - 1, 1)
    return min(hoeffding, bernstein)


def hier_to_flat_probs(logits_binary, logits_fine):
    """
    Decomposes hierarchical binary and fine logits into flat 3-class probability distribution:
      p(NORMAL)  = p_bin(NORMAL)
      p(DRUSEN)  = p_bin(ABNORMAL) * p_fine(DRUSEN)
      p(CNV)     = p_bin(ABNORMAL) * p_fine(CNV)
    """
    p_bin  = F.softmax(logits_binary, dim=-1)
    p_fine = F.softmax(logits_fine,   dim=-1)
    p_normal = p_bin[:, 0]
    p_drusen = p_bin[:, 1] * p_fine[:, 0]
    p_cnv    = p_bin[:, 1] * p_fine[:, 1]
    probs = torch.stack([p_normal, p_drusen, p_cnv], dim=1)
    return probs, p_bin, p_fine


@torch.no_grad()
def compute_hier_risk(probs_flat, risk_matrix=None):
    """r(c|x) = sum_y R[y,c] * p(y|x) for each class candidate c."""
    if risk_matrix is None:
        risk_matrix = get_clinical_risk_matrix(probs_flat.device)
    else:
        risk_matrix = risk_matrix.to(probs_flat.device)
    return probs_flat @ risk_matrix


class MemoryBank:
    """FIFO queue storing recent projector embeddings and smoothed pseudo-label distributions."""
    def __init__(self, size=GRAPH_QUEUE, dim=GRAPH_LOW_DIM,
                 num_classes=NUM_CLASSES, device=None):
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.size   = size
        self.embeds = torch.zeros(size, dim, device=device)
        self.probs  = torch.zeros(size, num_classes, device=device)
        self.ptr    = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, embeds, probs):
        n = embeds.size(0)
        idx = (torch.arange(n, device=embeds.device) + self.ptr) % self.size
        self.embeds[idx] = embeds.detach()
        self.probs[idx]  = probs.detach()
        self.ptr    = int((self.ptr + n) % self.size)
        self.filled = min(self.filled + n, self.size)

    @torch.no_grad()
    def is_ready(self, min_fill=None):
        return self.filled >= (min_fill if min_fill is not None else self.size)

    @torch.no_grad()
    def view(self):
        return self.embeds[:self.filled], self.probs[:self.filled]


@torch.no_grad()
def conformal_risk_control_search(model_, volume_module_, calib_loader_, calib_df_,
                                   lambda_grid=CRC_LAMBDA_GRID, delta=CRC_DELTA,
                                   risk_budget=RISK_BUDGET, device=None):
    """
    Patient-grouped Conformal Risk Control search (Angelopoulos et al., ICLR 2024).
    Calculates Hoeffding UCB over per-patient means to certify risk bound.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    was_training = model_.training
    model_.eval(); volume_module_.eval()

    all_probs, all_true = [], []
    for xb, yb in calib_loader_:
        xb = xb.to(device, non_blocking=True)
        logits_binary, logits_fine, _ = model_(xb)
        probs, _, _ = hier_to_flat_probs(logits_binary, logits_fine)
        all_probs.append(probs.cpu())
        all_true.append(yb)
    all_probs = torch.cat(all_probs, dim=0)
    all_true  = torch.cat(all_true, dim=0)
    patients  = calib_df_['patient'].tolist()

    risk_per_class = compute_hier_risk(all_probs)
    admitted_class = risk_per_class.argmin(dim=1)
    min_risk       = risk_per_class.min(dim=1).values

    is_disease = (all_true != NORMAL_IDX)
    undergrades = is_disease & (admitted_class == NORMAL_IDX)

    patient_ids = sorted(set(patients))
    n_patients = len(patient_ids)
    patient_pos = {p: [] for p in patient_ids}
    for i, p in enumerate(patients):
        patient_pos[p].append(i)

    best_lambda = float(lambda_grid[0])
    ucb_at_best = None
    diagnostics = []

    for lam in lambda_grid:
        admit_mask = (min_risk <= lam)
        loss_per_image = (undergrades & admit_mask).float()
        patient_means = torch.tensor([
            loss_per_image[patient_pos[p]].mean().item() if patient_pos[p] else 0.0
            for p in patient_ids
        ])
        mean_risk = patient_means.mean().item()

        hoeffding_radius = math.sqrt(math.log(1.0 / delta) / (2.0 * n_patients))
        _var_hat = float(patient_means.var(unbiased=True).item()) if n_patients > 1 else 0.0
        bernstein_radius = (
            math.sqrt(2.0 * max(_var_hat, 0.0) * math.log(2.0 / delta) / n_patients)
            + 3.0 * math.log(2.0 / delta) / max(n_patients - 1, 1)
        )
        radius = min(hoeffding_radius, bernstein_radius)
        ucb = mean_risk + radius
        diagnostics.append((float(lam), mean_risk, ucb, float(admit_mask.float().mean())))

        if ucb <= risk_budget:
            best_lambda = float(lam)
            ucb_at_best = ucb
        else:
            break

    if was_training:
        model_.train(); volume_module_.train()

    coverage_at_best = float((min_risk <= best_lambda).float().mean())
    return {
        'lambda_hat': best_lambda,
        'ucb_at_lambda_hat': ucb_at_best,
        'coverage_at_lambda_hat': coverage_at_best,
        'n_patients': n_patients,
        'search_exhausted': ucb_at_best is None,
        'diagnostics': diagnostics,
    }


def update_dual_variable(observed_coverage, target=COVERAGE_TARGET,
                          lr=DUAL_LR, mu_max=DUAL_MU_MAX):
    """Projected gradient ascent on dual multiplier mu for coverage target constraint."""
    global dual_mu
    violation = target - observed_coverage
    dual_mu = float(np.clip(dual_mu + lr * violation, 0.0, mu_max))
    return dual_mu


def hierarchical_admission_rule(logits_binary, logits_fine, lambda_hat,
                                 min_fine_conf=CRC_MIN_FINE_CONF, mu=0.0,
                                 probs_override=None, risk_matrix=None):
    """
    Idea 1 admission rule: admits full or partial pseudo-label depending on risk bound & fine confidence.
    """
    if probs_override is None:
        probs, p_bin, p_fine = hier_to_flat_probs(logits_binary, logits_fine)
    else:
        probs = probs_override
        p_normal   = probs[:, NORMAL_IDX]
        p_abnormal = probs[:, DRUSEN_IDX] + probs[:, CNV_IDX]
        p_bin = torch.stack([p_normal, p_abnormal], dim=1)
        _den  = p_abnormal.clamp_min(1e-12).unsqueeze(1)
        p_fine = torch.stack([probs[:, DRUSEN_IDX], probs[:, CNV_IDX]], dim=1) / _den

    if risk_matrix is None:
        risk_matrix = get_clinical_risk_matrix(probs.device)
    else:
        risk_matrix = risk_matrix.to(probs.device)

    risk = compute_hier_risk(probs, risk_matrix)
    effective_lambda = lambda_hat * (1.0 + mu)

    min_risk, admitted_class = risk.min(dim=1)
    normal_ok   = (admitted_class == NORMAL_IDX) & (min_risk <= effective_lambda)
    abnormal_ok = (admitted_class != NORMAL_IDX) & (min_risk <= effective_lambda)

    fine_conf, fine_argmax = p_fine.max(dim=1)
    fine_resolved = abnormal_ok & (fine_conf >= min_fine_conf)

    # Coarse risk evaluation for partial labels
    _false_alarm_cost = risk_matrix[NORMAL_IDX, DRUSEN_IDX]
    coarse_risk = probs[:, NORMAL_IDX] * _false_alarm_cost
    p_abnormal  = p_bin[:, 1]
    coarse_ok   = ((coarse_risk <= effective_lambda)
                    & (p_abnormal >= PARTIAL_MIN_BINARY_CONF))
    fine_partial = coarse_ok & (fine_conf < min_fine_conf) & (~fine_resolved)

    admit_mask = (normal_ok | fine_resolved | fine_partial).float()
    is_partial = fine_partial

    hard_target = torch.full_like(admitted_class, fill_value=NORMAL_IDX)
    hard_target = torch.where(normal_ok, torch.full_like(hard_target, NORMAL_IDX), hard_target)
    fine_class = torch.where(fine_argmax == 0,
                              torch.full_like(hard_target, DRUSEN_IDX),
                              torch.full_like(hard_target, CNV_IDX))
    hard_target = torch.where(fine_resolved, fine_class, hard_target)

    return admit_mask, is_partial, hard_target, p_bin, p_fine
