from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from config import WINDOW, VOLUME_TRANSFORMER_LAYERS, VOLUME_TRANSFORMER_HEADS, VOLUME_TRANSFORMER_DROPOUT


class Normalize(nn.Module):
    """L-p normalization layer (SimCLR/CoMatch style)."""
    def __init__(self, power=2):
        super().__init__()
        self.power = power

    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1. / self.power)
        return x.div(norm)


class HierEffNetWithProj(nn.Module):
    """
    EfficientNet-B0 backbone + hierarchical (binary/fine) classifier heads +
    SimCLR-v2-style projection head:
      fc_binary : NORMAL(0) vs ABNORMAL(1)
      fc_fine   : DRUSEN(0) vs CNV(1), conditional on ABNORMAL
    """
    def __init__(self, low_dim=64, pretrained=True, dropout=0.2):
        super().__init__()
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = tvm.efficientnet_b0(weights=weights)
        feat_dim = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        self.drop       = nn.Dropout(p=dropout)
        self.fc_binary  = nn.Linear(feat_dim, 2)
        self.fc_fine    = nn.Linear(feat_dim, 2)

        self.feat_dim = feat_dim
        self.low_dim  = low_dim
        self.l2norm   = Normalize(2)
        self.fc1      = nn.Linear(feat_dim, feat_dim)
        self.bn1      = nn.BatchNorm1d(feat_dim)
        self.relu_mlp = nn.ReLU(inplace=True)
        self.fc2      = nn.Linear(feat_dim, low_dim)

    def backbone_features(self, x):
        return self.backbone(x)

    def heads_from_feat(self, feat):
        logits_binary = self.fc_binary(self.drop(feat))
        logits_fine   = self.fc_fine(self.drop(feat))
        return logits_binary, logits_fine

    def proj_from_feat(self, feat):
        pfeat = self.fc1(feat)
        pfeat = self.bn1(pfeat)
        pfeat = self.relu_mlp(pfeat)
        pfeat = self.fc2(pfeat)
        return self.l2norm(pfeat)

    def forward(self, x):
        feat = self.backbone_features(x)
        logits_binary, logits_fine = self.heads_from_feat(feat)
        pfeat = self.proj_from_feat(feat)
        return logits_binary, logits_fine, pfeat


class VolumeContextEncoder(nn.Module):
    """
    VISTA-OCT volume context Transformer encoder processing neighboring B-scans.
    """
    def __init__(self, feat_dim, window=WINDOW, n_layers=VOLUME_TRANSFORMER_LAYERS,
                 n_heads=VOLUME_TRANSFORMER_HEADS, dropout=VOLUME_TRANSFORMER_DROPOUT):
        super().__init__()
        assert window % 2 == 1, 'WINDOW must be odd (centered on target scan).'
        self.window = window
        self.center = window // 2
        self.pos_embed = nn.Embedding(window + 1, feat_dim)
        self.pad_idx = window
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim, nhead=n_heads, dim_feedforward=feat_dim * 2,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.fc_binary = nn.Linear(feat_dim, 2)
        self.fc_fine   = nn.Linear(feat_dim, 2)

    def forward(self, window_feats, pad_mask):
        B, W, D = window_feats.shape
        rel_idx = torch.arange(W, device=window_feats.device).unsqueeze(0).expand(B, W).clone()
        rel_idx = torch.where(pad_mask, torch.full_like(rel_idx, self.pad_idx), rel_idx)
        x = window_feats + self.pos_embed(rel_idx)

        all_padded = pad_mask.all(dim=1)
        safe_mask = pad_mask.clone()
        safe_mask[all_padded] = False
        ctx = self.encoder(x, src_key_padding_mask=safe_mask)
        ctx_target = ctx[:, self.center, :]
        logits_binary = self.fc_binary(ctx_target)
        logits_fine   = self.fc_fine(ctx_target)
        return logits_binary, logits_fine, ctx_target


class ModelEMA(object):
    """Exponential Moving Average wrapper for PyTorch modules."""
    def __init__(self, device, model, decay=0.999):
        self.ema = deepcopy(model)
        self.ema.to(device)
        self.ema.eval()
        self.decay = decay
        self.param_keys = [k for k, _ in self.ema.named_parameters()]
        self.buffer_keys = [k for k, _ in self.ema.named_buffers()]
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        with torch.no_grad():
            msd = model.state_dict()
            esd = self.ema.state_dict()
            for k in self.param_keys:
                model_v = msd[k].detach()
                ema_v = esd[k]
                esd[k].copy_(ema_v * self.decay + (1. - self.decay) * model_v)
            for k in self.buffer_keys:
                esd[k].copy_(msd[k])

    @torch.no_grad()
    def __call__(self, data):
        return self.ema(data)
