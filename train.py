import math
import os
import gc
import time
import json
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

from config import (
    NUM_CLASSES, NORMAL_IDX, DRUSEN_IDX, CNV_IDX, THRESHOLD,
    TAU_0, ALPHA, TAU_MIN, TAU_MAX, CLASS_EMA_MOMENTUM, EMA_DECAY,
    VAL_SELECT_AUC_WEIGHT, TOTAL_STEPS, EVAL_STEP, NUM_EPOCHS,
    OPT_LR, OPT_MOM, OPT_WD, OPT_NESTEROV, SCHED_WARMUP_STEPS, SCHED_NUM_CYCLES,
    USE_HIER_CONFORMAL, USE_VOLUME_TEACHER, USE_CAPT, USE_GRAPH_SMOOTHING,
    USE_SOFT_PSEUDO_LABELS, GRAPH_QUEUE, GRAPH_QUEUE_WARMUP, GRAPH_ALPHA, GRAPH_T,
    GRAPH_CONTRAST_TH, LAMBDA_C, LAMBDA_U, RISK_BUDGET, CRC_LAMBDA_GRID, IMG_SIZE
)
from conformal import (
    hier_to_flat_probs, hierarchical_admission_rule, conformal_risk_control_search,
    update_dual_variable, MemoryBank, dual_mu
)
from volume_teacher import dual_teacher_agreement

class_ema_counts = torch.ones(NUM_CLASSES) / NUM_CLASSES


def update_class_ema(p_targets_u, max_probs, momentum=CLASS_EMA_MOMENTUM, device=None):
    global class_ema_counts
    if device is not None:
        class_ema_counts = class_ema_counts.to(device)
    with torch.no_grad():
        confident = max_probs.ge(TAU_MIN)
        if confident.sum() == 0:
            return
        batch_counts = torch.zeros(NUM_CLASSES, device=class_ema_counts.device)
        for c in range(NUM_CLASSES):
            batch_counts[c] = (p_targets_u[confident] == c).float().sum()
        batch_dist = batch_counts / batch_counts.sum().clamp(min=1e-12)
        class_ema_counts = momentum * class_ema_counts + (1 - momentum) * batch_dist


def compute_class_thresholds(device=None):
    global class_ema_counts
    if device is not None:
        class_ema_counts = class_ema_counts.to(device)
    r_c = class_ema_counts.clamp(min=1e-12)
    uniform = 1.0 / NUM_CLASSES
    tau = TAU_0 + ALPHA * torch.log(r_c / uniform)
    return tau.clamp(min=TAU_MIN, max=TAU_MAX)


def cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps,
                                num_cycles=SCHED_NUM_CYCLES, last_epoch=-1):
    def _lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        no_progress = float(current_step - num_warmup_steps) / \
            float(max(1, num_training_steps - num_warmup_steps))
        return max(0., math.cos(math.pi * num_cycles * no_progress))
    return LambdaLR(optimizer, _lr_lambda, last_epoch)


def fixmatch_step(data_x, data_u, model_, volume_module_, lambda_hat,
                 bank=None, step=0, device=None,
                 use_hier_conformal=USE_HIER_CONFORMAL,
                 use_volume_teacher=USE_VOLUME_TEACHER,
                 use_capt=USE_CAPT,
                 use_graph_smoothing=USE_GRAPH_SMOOTHING,
                 use_soft_pseudo_labels=USE_SOFT_PSEUDO_LABELS):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    inputs_x, targets_x = data_x
    (inputs_u_w, inputs_u_s, inputs_u_s2, window_stack, pad_mask), targets_u = data_u

    targets_x = targets_x.to(device)
    targets_u = targets_u.to(device)
    window_stack = window_stack.to(device, non_blocking=True)
    pad_mask = pad_mask.to(device, non_blocking=True)

    inputs_x = inputs_x.to(device)
    inputs_u_w = inputs_u_w.to(device)
    inputs_u_s = inputs_u_s.to(device)
    inputs_u_s2 = inputs_u_s2.to(device)
    B_x, B_u = inputs_x.shape[0], inputs_u_w.shape[0]

    contrastive_active = bool(use_graph_smoothing and bank is not None
                               and bank.is_ready() and step > GRAPH_QUEUE_WARMUP)

    # ── Labeled forward pass ──────────────────────────────────────────────────
    logits_binary_x, logits_fine_x, _ = model_(inputs_x)
    is_abnormal_x = (targets_x != NORMAL_IDX)
    binary_target_x = is_abnormal_x.long()
    Lx_binary = F.cross_entropy(logits_binary_x, binary_target_x, reduction='mean')

    if is_abnormal_x.any():
        fine_target_x = torch.where(targets_x == CNV_IDX,
                                     torch.ones_like(targets_x), torch.zeros_like(targets_x))
        Lx_fine = F.cross_entropy(logits_fine_x[is_abnormal_x], fine_target_x[is_abnormal_x],
                                   reduction='mean')
    else:
        Lx_fine = logits_fine_x.sum() * 0
    Lx = Lx_binary + Lx_fine

    # ── Unlabeled forward pass ────────────────────────────────────────────────
    if use_graph_smoothing:
        inputs_u_cat = torch.cat([inputs_u_w, inputs_u_s, inputs_u_s2], dim=0)
        logits_binary_u, logits_fine_u, pfeat_u = model_(inputs_u_cat)
        logits_binary_u_w, logits_binary_u_s, logits_binary_u_s2 = logits_binary_u.chunk(3)
        logits_fine_u_w,   logits_fine_u_s,   logits_fine_u_s2   = logits_fine_u.chunk(3)
        pfeat_u_w, pfeat_u_s1, pfeat_u_s2 = pfeat_u.chunk(3)
    else:
        inputs_u_cat = torch.cat([inputs_u_w, inputs_u_s], dim=0)
        logits_binary_u, logits_fine_u, pfeat_u = model_(inputs_u_cat)
        logits_binary_u_w, logits_binary_u_s = logits_binary_u.chunk(2)
        logits_fine_u_w,   logits_fine_u_s   = logits_fine_u.chunk(2)
        pfeat_u_w, pfeat_u_s1 = pfeat_u.chunk(2)
        pfeat_u_s2 = None
        logits_binary_u_s2 = logits_fine_u_s2 = None

    if use_volume_teacher:
        with torch.no_grad():
            feat_window = model_.backbone_features(
                window_stack.view(B_u * window_stack.shape[1], 3, IMG_SIZE, IMG_SIZE)
            ).view(B_u, window_stack.shape[1], -1)
        vol_logits_binary_w, vol_logits_fine_w, _ = volume_module_(feat_window, pad_mask)
        agree_mask = dual_teacher_agreement(
            logits_binary_u_w.detach(), logits_fine_u_w.detach(),
            vol_logits_binary_w.detach(), vol_logits_fine_w.detach())
    else:
        agree_mask = torch.ones(B_u, dtype=torch.bool, device=device)
        vol_logits_binary_w = vol_logits_fine_w = None

    # ── Pseudo-label generation ──────────────────────────────────────────────
    with torch.no_grad():
        q_raw, _, _ = hier_to_flat_probs(logits_binary_u_w.detach(),
                                          logits_fine_u_w.detach())
        if contrastive_active:
            bank_e, bank_p = bank.view()
            A = torch.softmax(pfeat_u_w.detach() @ bank_e.t() / GRAPH_T, dim=1)
            q_smooth = GRAPH_ALPHA * q_raw + (1.0 - GRAPH_ALPHA) * (A @ bank_p)
            q_smooth = q_smooth / q_smooth.sum(dim=1, keepdim=True).clamp(min=1e-12)
        else:
            q_smooth = q_raw
        smooth_shift = (q_smooth - q_raw).abs().sum(dim=1).mean()

    if use_capt:
        with torch.no_grad():
            max_probs, p_targets_u = q_smooth.max(dim=-1)
            update_class_ema(p_targets_u, max_probs, device=device)
        tau_c = compute_class_thresholds(device=device)
    else:
        max_probs, p_targets_u = q_smooth.max(dim=-1)
        tau_c = torch.full((NUM_CLASSES,), THRESHOLD, device=device)

    if use_hier_conformal:
        admit_mask, is_partial, hard_target, p_bin_w, p_fine_w = hierarchical_admission_rule(
            logits_binary_u_w.detach(), logits_fine_u_w.detach(), lambda_hat,
            mu=dual_mu, probs_override=q_smooth if contrastive_active else None)
    else:
        admit_mask = max_probs.ge(tau_c[p_targets_u]).float()
        is_partial = torch.zeros(B_u, dtype=torch.bool, device=device)
        hard_target = p_targets_u
        p_bin_w = p_fine_w = None

    conf_full = max_probs.ge(tau_c[p_targets_u]).float()
    conf_mask = torch.where(is_partial, torch.ones_like(conf_full), conf_full)
    final_admit_mask = admit_mask * agree_mask.float() * conf_mask

    # ── Soft/Hard Unlabeled Loss ─────────────────────────────────────────────
    if use_soft_pseudo_labels:
        q_soft = q_smooth
    else:
        q_soft = F.one_hot(hard_target, num_classes=NUM_CLASSES).float()

    def _hier_soft_ce(_lb, _lf):
        _logp_bin  = F.log_softmax(_lb, dim=1)
        _logp_fine = F.log_softmax(_lf, dim=1)
        _q_abn = q_soft[:, DRUSEN_IDX] + q_soft[:, CNV_IDX]
        _binary = -(q_soft[:, NORMAL_IDX] * _logp_bin[:, 0] + _q_abn * _logp_bin[:, 1])
        _fine   = -(q_soft[:, DRUSEN_IDX] * _logp_fine[:, 0]
                     + q_soft[:, CNV_IDX] * _logp_fine[:, 1])
        return _binary, _fine

    full_mask = final_admit_mask * (~is_partial).float()
    _ce_bin_s1, _ce_fine_s1 = _hier_soft_ce(logits_binary_u_s, logits_fine_u_s)
    if logits_binary_u_s2 is not None:
        _ce_bin_s2, _ce_fine_s2 = _hier_soft_ce(logits_binary_u_s2, logits_fine_u_s2)
        _ce_binary = 0.5 * (_ce_bin_s1 + _ce_bin_s2)
        _ce_fine   = 0.5 * (_ce_fine_s1 + _ce_fine_s2)
    else:
        _ce_binary, _ce_fine = _ce_bin_s1, _ce_fine_s1

    Lu_binary    = (_ce_binary * full_mask).mean()
    Lu_fine_full = (_ce_fine   * full_mask).mean()

    partial_mask = final_admit_mask * is_partial.float()

    def _partial_nll(_lb, _lf):
        _probs_s, _, _ = hier_to_flat_probs(_lb, _lf)
        _p_abn_s = _probs_s[:, DRUSEN_IDX] + _probs_s[:, CNV_IDX]
        return -torch.log(_p_abn_s.clamp_min(1e-8))

    _pnll = _partial_nll(logits_binary_u_s, logits_fine_u_s)
    if logits_binary_u_s2 is not None:
        _pnll = 0.5 * (_pnll + _partial_nll(logits_binary_u_s2, logits_fine_u_s2))
    Lu_partial = (_pnll * partial_mask).mean()

    Lu = Lu_binary + Lu_fine_full + Lu_partial

    # ── Graph contrastive loss ───────────────────────────────────────────────
    Lc = torch.zeros((), device=device)
    if contrastive_active and B_u > 1 and pfeat_u_s2 is not None:
        with torch.no_grad():
            Q = q_smooth @ q_smooth.t()
            Q = torch.where(Q < GRAPH_CONTRAST_TH, torch.zeros_like(Q), Q)
            Q = Q + torch.eye(B_u, device=device)
            Q = Q / Q.sum(dim=1, keepdim=True).clamp(min=1e-12)
        sim = torch.exp(pfeat_u_s1 @ pfeat_u_s2.t() / GRAPH_T)
        log_p = torch.log(sim / sim.sum(dim=1, keepdim=True).clamp(min=1e-12))
        Lc = -(Q * log_p).sum() / B_u

    loss = Lx + LAMBDA_U * Lu + LAMBDA_C * Lc

    if use_graph_smoothing and bank is not None:
        bank.enqueue(pfeat_u_w, q_smooth)

    with torch.no_grad():
        right = (hard_target == targets_u).float() * full_mask
        pseudo_acc = right.sum() / full_mask.sum().clamp_min(1.0)
        coverage = final_admit_mask.mean()
        partial_rate = (partial_mask.sum() / final_admit_mask.sum().clamp_min(1.0))
        agreement_rate = agree_mask.float().mean()
        conf_rate = conf_mask.mean()
        normal_rate = (((hard_target == NORMAL_IDX).float() * final_admit_mask).sum()
                        / final_admit_mask.sum().clamp_min(1.0))

    out = {
        'loss': loss, 'loss_x': Lx, 'loss_u': Lu, 'loss_c': Lc.detach(),
        'loss_u_full': Lu_binary + Lu_fine_full, 'loss_u_partial': Lu_partial,
        'mask_prob': coverage, 'pseudo_acc': pseudo_acc,
        'partial_rate': partial_rate, 'agreement_rate': agreement_rate,
        'conf_rate': conf_rate, 'normal_rate': normal_rate,
        'smooth_shift': smooth_shift,
        'smoothing_on': torch.tensor(float(contrastive_active), device=device),
        'tau_c': tau_c.detach().cpu(),
    }
    return out


@torch.no_grad()
def evaluate_val(model_, val_loader, device):
    model_.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_targets = [], []
    for xb, yb in val_loader:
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

    vl_ohe = np.zeros((len(all_targets), NUM_CLASSES))
    vl_ohe[np.arange(len(all_targets)), all_targets] = 1
    vl_auc = roc_auc_score(vl_ohe, all_probs, average='macro', multi_class='ovr')

    return total_loss / total, correct / total, vl_auc


def run_training_loop(model, volume_module, loaders, calib_df, output_dir, run_name=RUN_NAME,
                      device=None, total_steps=TOTAL_STEPS, eval_step=EVAL_STEP,
                      use_hier_conformal=USE_HIER_CONFORMAL, use_volume_teacher=USE_VOLUME_TEACHER,
                      use_capt=USE_CAPT, use_graph_smoothing=USE_GRAPH_SMOOTHING,
                      use_soft_pseudo_labels=USE_SOFT_PSEUDO_LABELS, risk_budget=RISK_BUDGET):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs(output_dir, exist_ok=True)
    ckpt_best_path = os.path.join(output_dir, f'{run_name}_best.pt')

    optimizer = torch.optim.SGD(
        list(model.parameters()) + list(volume_module.parameters()),
        lr=OPT_LR, momentum=OPT_MOM, weight_decay=OPT_WD, nesterov=OPT_NESTEROV)

    scheduler = cosine_schedule_with_warmup(optimizer, SCHED_WARMUP_STEPS, total_steps)

    from models import ModelEMA
    ema_model  = ModelEMA(device, model, EMA_DECAY)
    ema_volume = ModelEMA(device, volume_module, EMA_DECAY)

    best_val_score = 0.0
    best_val_acc = 0.0
    history = defaultdict(list)

    labeled_iter   = iter(loaders['labeled'])
    unlabeled_iter = iter(loaders['unlabeled'])

    lambda_hat = float(CRC_LAMBDA_GRID[0])
    memory_bank = MemoryBank(device=device) if use_graph_smoothing else None

    running = defaultdict(float)
    running_n = 0
    t_epoch_start = time.time()
    t_train_start = time.time()

    step_bar = tqdm(range(1, total_steps + 1), desc=f'{run_name} steps', dynamic_ncols=True)

    for step in step_bar:
        model.train(); volume_module.train()
        try:
            data_x = next(labeled_iter)
        except StopIteration:
            labeled_iter = iter(loaders['labeled'])
            data_x = next(labeled_iter)
        try:
            data_u = next(unlabeled_iter)
        except StopIteration:
            unlabeled_iter = iter(loaders['unlabeled'])
            data_u = next(unlabeled_iter)

        optimizer.zero_grad(set_to_none=True)
        loss_dict = fixmatch_step(data_x, data_u, model, volume_module, lambda_hat,
                                   bank=memory_bank, step=step, device=device,
                                   use_hier_conformal=use_hier_conformal,
                                   use_volume_teacher=use_volume_teacher,
                                   use_capt=use_capt,
                                   use_graph_smoothing=use_graph_smoothing,
                                   use_soft_pseudo_labels=use_soft_pseudo_labels)
        loss_dict['loss'].backward()
        optimizer.step()
        scheduler.step()
        ema_model.update(model)
        ema_volume.update(volume_module)

        for k in ('loss', 'loss_x', 'loss_u', 'loss_c', 'mask_prob', 'pseudo_acc',
                  'partial_rate', 'agreement_rate', 'smooth_shift', 'smoothing_on',
                  'conf_rate', 'normal_rate'):
            running[k] += float(loss_dict[k].detach())
        running_n += 1

        if step % 20 == 0:
            step_bar.set_postfix(
                loss=f'{loss_dict["loss"].item():.3f}',
                cov=f'{loss_dict["mask_prob"].item():.2f}',
                p_acc=f'{loss_dict["pseudo_acc"].item():.2f}',
                lam=f'{lambda_hat:.2f}',
            )

        if step % eval_step == 0:
            epoch = step // eval_step
            avg = {k: running[k] / running_n for k in running}
            cur_lr = optimizer.param_groups[0]['lr']

            vl_loss, vl_acc, vl_auc = evaluate_val(ema_model.ema, loaders['val'], device)
            vl_score = VAL_SELECT_AUC_WEIGHT * vl_auc + (1.0 - VAL_SELECT_AUC_WEIGHT) * vl_acc
            is_best = vl_score > best_val_score

            if is_best:
                best_val_score = vl_score
                best_val_acc = vl_acc
                torch.save({
                    'step': step, 'epoch': epoch, 'val_acc': vl_acc, 'val_auc': vl_auc,
                    'val_score': vl_score,
                    'model_state_dict': model.state_dict(),
                    'volume_state_dict': volume_module.state_dict(),
                    'ema_state_dict': ema_model.ema.state_dict(),
                    'ema_volume_state_dict': ema_volume.ema.state_dict(),
                    'run': run_name, 'use_hier_conformal': use_hier_conformal,
                    'use_volume_teacher': use_volume_teacher, 'lambda_hat': lambda_hat,
                }, ckpt_best_path)

            dt = time.time() - t_epoch_start
            tag = ' <- best' if is_best else ''
            print(f'  ep {epoch}/{total_steps // eval_step} (step {step}/{total_steps}) | '
                  f'loss={avg["loss"]:.4f} Lx={avg["loss_x"]:.4f} Lu={avg["loss_u"]:.4f} | '
                  f'VlLoss={vl_loss:.4f} VlAcc={vl_acc:.3f} VlAUC={vl_auc:.4f} | '
                  f'lambda_hat={lambda_hat:.3f} | {dt:.1f}s |{tag}')

            history['loss'].append(avg['loss']); history['vl_acc'].append(vl_acc)
            history['vl_auc'].append(vl_auc); history['coverage'].append(avg['mask_prob'])
            history['pseudo_acc'].append(avg['pseudo_acc'])

            if use_hier_conformal:
                crc_result = conformal_risk_control_search(
                    ema_model.ema, ema_volume.ema, loaders['calib'], calib_df,
                    risk_budget=risk_budget, device=device)
                lambda_hat = crc_result['lambda_hat']
                history['crc_ucb'].append(crc_result['ucb_at_lambda_hat'])
                history['crc_search_exhausted'].append(crc_result['search_exhausted'])

            update_dual_variable(avg['mask_prob'])

            running = defaultdict(float)
            running_n = 0
            t_epoch_start = time.time()
            torch.cuda.empty_cache()
            gc.collect()

    return ema_model, ema_volume, history, ckpt_best_path
