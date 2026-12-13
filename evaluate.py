import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
)
from tqdm.auto import tqdm

from config import CLASSES, NUM_CLASSES, IDX2CLASS, BATCH_SIZE_LABELED, RISK_BUDGET, CRC_DELTA
from dataset import EvalOCTDataset
from conformal import hier_to_flat_probs, compute_hier_risk, hierarchical_admission_rule
from volume_teacher import risk_sensitive_volume_pool


@torch.no_grad()
def evaluate_scan_level(model_, loader, split='Test', device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_targets = [], []
    bar = tqdm(loader, desc=f'[{split}]', leave=False)
    for xb, yb in bar:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits_binary, logits_fine, _ = model_(xb)
        probs, _, _ = hier_to_flat_probs(logits_binary, logits_fine)
        loss = F.nll_loss(probs.clamp_min(1e-8).log(), yb)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(yb.cpu().numpy())
        bs = xb.size(0)
        total_loss += loss.item() * bs
        correct += (probs.argmax(1) == yb).sum().item()
        total += bs
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    return total_loss / total, correct / total, all_probs, all_targets


def compute_metrics(probs, targets, split_name='Test'):
    preds = probs.argmax(axis=1)
    p_names = [IDX2CLASS[i] for i in preds]
    t_names = [IDX2CLASS[i] for i in targets]
    ohe = np.zeros((len(targets), NUM_CLASSES))
    ohe[np.arange(len(targets)), targets] = 1
    try:
        auc_macro = roc_auc_score(ohe, probs, average='macro', multi_class='ovr')
        auc_weighted = roc_auc_score(ohe, probs, average='weighted', multi_class='ovr')
    except ValueError as e:
        print(f'  [warning] roc_auc_score failed ({e}) — reporting AUC as NaN.')
        auc_macro = auc_weighted = float('nan')

    metrics = {
        'accuracy':     accuracy_score(t_names, p_names),
        'precision':    precision_score(t_names, p_names, average='macro', zero_division=0),
        'recall':       recall_score(t_names, p_names, average='macro', zero_division=0),
        'f1_macro':     f1_score(t_names, p_names, average='macro', zero_division=0),
        'auc_macro':    auc_macro,
        'auc_weighted': auc_weighted,
    }
    print(f"\n{'-'*50}  {split_name}")
    for k, v in metrics.items():
        print(f'  {k:18s}: {v:.4f}')
    return metrics, preds, p_names, t_names


@torch.no_grad()
def evaluate_volume_level(model_, vol_index_, batch_size=BATCH_SIZE_LABELED, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_.eval()
    vol_probs, vol_true = [], []
    for vid, sub in vol_index_.items():
        ds = EvalOCTDataset(sub)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        scan_probs_list, scan_true_list = [], []
        for xb, yb in loader:
            xb = xb.to(device)
            lb, lf, _ = model_(xb)
            probs, _, _ = hier_to_flat_probs(lb, lf)
            scan_probs_list.append(probs.cpu())
            scan_true_list.append(yb)
        scan_probs = torch.cat(scan_probs_list, dim=0)
        scan_true  = torch.cat(scan_true_list, dim=0)
        scan_risk = compute_hier_risk(scan_probs)
        scan_cost = scan_risk.gather(1, scan_probs.argmax(dim=1, keepdim=True)).squeeze(1)
        pooled = risk_sensitive_volume_pool(scan_probs, scan_cost)
        vol_probs.append(pooled.numpy())
        vol_true.append(int(scan_true.mode().values.item()))
    return np.stack(vol_probs, axis=0), np.array(vol_true)


def run_full_evaluation(ckpt_path, loaders, test_vol_index, output_dir, run_name='TRIAGE_run',
                         use_hier_conformal=True, use_volume_teacher=True, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    from models import HierEffNetWithProj
    model = HierEffNetWithProj(pretrained=False).to(device)
    model.load_state_dict(ckpt['ema_state_dict'])
    lambda_hat = ckpt.get('lambda_hat', 3.0)

    print(f"\nLoaded checkpoint (step {ckpt.get('step', '?')}, val_acc={ckpt.get('val_acc', 0.0):.4f}, "
          f"lambda_hat={lambda_hat:.4f})")

    # Scan-level metrics
    _, _, test_probs, test_targets = evaluate_scan_level(model, loaders['test'], split='Test', device=device)
    test_metrics, test_preds_idx, test_pred_names, test_true_names = compute_metrics(
        test_probs, test_targets, split_name=f'{run_name} — Scan-Level')

    f1_per_class = f1_score(test_true_names, test_pred_names, labels=CLASSES, average=None, zero_division=0)
    test_metrics['f1_per_class'] = {c: float(f) for c, f in zip(CLASSES, f1_per_class)}

    # Plot Confusion Matrix
    cm = confusion_matrix(test_true_names, test_pred_names, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES).plot(
        cmap='Blues', ax=ax, values_format='d')
    ax.set_title(f'{run_name} — Confusion Matrix', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    cm_path = os.path.join(output_dir, f'{run_name}_confusion_matrix.png')
    plt.savefig(cm_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'Saved confusion matrix plot to {cm_path}')

    # Under-Grading Rate (UGR)
    _i_normal, _i_drusen, _i_cnv = CLASSES.index('NORMAL'), CLASSES.index('DRUSEN'), CLASSES.index('CNV')
    _drusen_total = cm[_i_drusen, :].sum()
    _cnv_total = cm[_i_cnv, :].sum()
    _disease_total = _drusen_total + _cnv_total
    _drusen_missed = cm[_i_drusen, _i_normal]
    _cnv_missed = cm[_i_cnv, _i_normal]
    ugr_combined = ((_drusen_missed + _cnv_missed) / _disease_total
                    if _disease_total > 0 else float('nan'))
    test_metrics['under_grading_rate'] = {
        'combined': float(ugr_combined),
        'drusen_missed_as_normal': float(_drusen_missed / _drusen_total) if _drusen_total > 0 else float('nan'),
        'cnv_missed_as_normal': float(_cnv_missed / _cnv_total) if _cnv_total > 0 else float('nan'),
    }
    print(f'Under-Grading Rate (UGR) combined: {ugr_combined:.4f}')

    # Partial label rate
    if use_hier_conformal:
        with torch.no_grad():
            all_admit, all_partial = [], []
            for xb, yb in loaders['test']:
                xb = xb.to(device)
                lb, lf, _ = model(xb)
                admit, is_partial, _, _, _ = hierarchical_admission_rule(lb, lf, lambda_hat, mu=0.0)
                all_admit.append(admit.cpu()); all_partial.append(is_partial.cpu())
            all_admit = torch.cat(all_admit); all_partial = torch.cat(all_partial)
        partial_rate_test = float((all_partial.float() * all_admit).sum() / all_admit.sum().clamp_min(1))
        coverage_test = float(all_admit.float().mean())
        test_metrics['partial_label_rate'] = partial_rate_test
        test_metrics['coverage_at_lambda_hat_test'] = coverage_test
        print(f'Partial-label rate on test: {partial_rate_test:.4f} (coverage={coverage_test:.4f})')

    # Volume-level metrics
    test_vol_probs, test_vol_true = evaluate_volume_level(model, test_vol_index, device=device)
    vol_metrics, _, _, _ = compute_metrics(
        test_vol_probs, test_vol_true, split_name=f'{run_name} — Volume-Level')
    test_metrics['volume_level'] = vol_metrics

    # Save JSON report
    json_path = os.path.join(output_dir, f'{run_name}_metrics.json')
    with open(json_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    print(f'Saved test metrics JSON to {json_path}')

    print('\nClassification Report:')
    print(classification_report(test_true_names, test_pred_names, labels=CLASSES, target_names=CLASSES, digits=4))

    return test_metrics
