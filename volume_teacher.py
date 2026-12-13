import torch
import torch.nn.functional as F


@torch.no_grad()
def dual_teacher_agreement(single_logits_binary, single_logits_fine,
                            volume_logits_binary, volume_logits_fine):
    """
    Idea 3 VISTA-OCT agreement gate:
    Checks if single-scan teacher and volume-context teacher predictions match
    at both the binary and fine classification levels.
    """
    single_bin_argmax = single_logits_binary.argmax(dim=-1)
    volume_bin_argmax = volume_logits_binary.argmax(dim=-1)
    bin_agree = single_bin_argmax == volume_bin_argmax

    both_abnormal = (single_bin_argmax == 1) & (volume_bin_argmax == 1)
    single_fine_argmax = single_logits_fine.argmax(dim=-1)
    volume_fine_argmax = volume_logits_fine.argmax(dim=-1)
    fine_agree = single_fine_argmax == volume_fine_argmax

    agree = bin_agree & (~both_abnormal | fine_agree)
    return agree


@torch.no_grad()
def risk_sensitive_volume_pool(scan_probs, scan_risk_admitted_class_cost):
    """
    Risk-sensitive inverse-cost weighted volume pooling for evaluation.
    Prevents a small number of severe B-scans from being diluted by normal scans.
    """
    inv_weight = 1.0 / (scan_risk_admitted_class_cost.clamp_min(1e-3))
    inv_weight = inv_weight / inv_weight.sum()
    pooled_logit = (scan_probs.clamp_min(1e-8).log() * inv_weight.unsqueeze(1)).sum(dim=0)
    return F.softmax(pooled_logit, dim=0)
