import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import PIL.ImageOps
import PIL.ImageEnhance
import PIL.ImageDraw

import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
import torchvision.transforms as T
from sklearn.model_selection import GroupShuffleSplit

from config import (
    CLASSES, CLASS2IDX, IMG_SIZE, SEED, BATCH_SIZE_LABELED, MU, NUM_WORKERS,
    TRAIN_RATIO, VAL_HELDOUT_RATIO, CALIB_RATIO, WINDOW,
    DEFAULT_KAGGLE_CSV, DEFAULT_KAGGLE_IMG, DEFAULT_LOCAL_CSV, DEFAULT_LOCAL_IMG,
    USE_GRAPH_SMOOTHING
)

# ── RandAugment Utilities ────────────────────────────────────────────────────
PARAMETER_MAX = 10


def AutoContrast(img, **kwarg):
    return PIL.ImageOps.autocontrast(img)


def Brightness(img, v, max_v, bias=0):
    v = float(v) * max_v / PARAMETER_MAX + bias
    return PIL.ImageEnhance.Brightness(img).enhance(v)


def Color(img, v, max_v, bias=0):
    v = float(v) * max_v / PARAMETER_MAX + bias
    return PIL.ImageEnhance.Color(img).enhance(v)


def Contrast(img, v, max_v, bias=0):
    v = float(v) * max_v / PARAMETER_MAX + bias
    return PIL.ImageEnhance.Contrast(img).enhance(v)


def CutoutAbs(img, v, **kwarg):
    w, h = img.size
    x0 = np.random.uniform(0, w)
    y0 = np.random.uniform(0, h)
    x0 = int(max(0, x0 - v / 2.))
    y0 = int(max(0, y0 - v / 2.))
    x1 = int(min(w, x0 + v))
    y1 = int(min(h, y0 + v))
    xy = (x0, y0, x1, y1)
    color = (127, 127, 127)
    img = img.copy()
    PIL.ImageDraw.Draw(img).rectangle(xy, color)
    return img


def Equalize(img, **kwarg):
    return PIL.ImageOps.equalize(img)


def Identity(img, **kwarg):
    return img


def Posterize(img, v, max_v, bias=0):
    v = int(v * max_v / PARAMETER_MAX) + bias
    return PIL.ImageOps.posterize(img, v)


def Rotate(img, v, max_v, bias=0):
    v = int(v * max_v / PARAMETER_MAX) + bias
    if random.random() < 0.5:
        v = -v
    return img.rotate(v)


def Sharpness(img, v, max_v, bias=0):
    v = float(v) * max_v / PARAMETER_MAX + bias
    return PIL.ImageEnhance.Sharpness(img).enhance(v)


def ShearX(img, v, max_v, bias=0):
    v = float(v) * max_v / PARAMETER_MAX + bias
    if random.random() < 0.5:
        v = -v
    return img.transform(img.size, Image.AFFINE, (1, v, 0, 0, 1, 0))


def ShearY(img, v, max_v, bias=0):
    v = float(v) * max_v / PARAMETER_MAX + bias
    if random.random() < 0.5:
        v = -v
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, v, 1, 0))


def Solarize(img, v, max_v, bias=0):
    v = int(v * max_v / PARAMETER_MAX) + bias
    return PIL.ImageOps.solarize(img, 256 - v)


def TranslateX(img, v, max_v, bias=0):
    v = float(v) * max_v / PARAMETER_MAX + bias
    if random.random() < 0.5:
        v = -v
    v = int(v * img.size[0])
    return img.transform(img.size, Image.AFFINE, (1, 0, v, 0, 1, 0))


def TranslateY(img, v, max_v, bias=0):
    v = float(v) * max_v / PARAMETER_MAX + bias
    if random.random() < 0.5:
        v = -v
    v = int(v * img.size[1])
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, v))


def fixmatch_augment_pool():
    return [(AutoContrast, None, None),
            (Brightness, 0.9, 0.05),
            (Color, 0.9, 0.05),
            (Contrast, 0.9, 0.05),
            (Equalize, None, None),
            (Identity, None, None),
            (Posterize, 4, 4),
            (Rotate, 30, 0),
            (Sharpness, 0.9, 0.05),
            (ShearX, 0.3, 0),
            (ShearY, 0.3, 0),
            (Solarize, 256, 0),
            (TranslateX, 0.3, 0),
            (TranslateY, 0.3, 0)]


class RandAugmentMC(object):
    def __init__(self, n=2, m=10):
        assert n >= 1
        assert 1 <= m <= 10
        self.n = n
        self.m = m
        self.augment_pool = fixmatch_augment_pool()

    def __call__(self, img):
        ops = random.choices(self.augment_pool, k=self.n)
        for op, max_v, bias in ops:
            v = np.random.randint(1, self.m)
            if random.random() < 0.5:
                img = op(img, v=v, max_v=max_v, bias=bias)
        img = CutoutAbs(img, int(32 * 0.5))
        return img


# ── Transform Pipelines ───────────────────────────────────────────────────────
_NORM = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

weak_transform = T.Compose([
    T.RandomHorizontalFlip(),
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(), _NORM,
])

strong_transform = T.Compose([
    T.RandomHorizontalFlip(),
    T.Resize(256),
    T.CenterCrop(224),
    RandAugmentMC(n=2, m=10),
    T.ToTensor(), _NORM,
])

eval_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(), _NORM,
])


# ── Helper Path Resolvers ─────────────────────────────────────────────────────
def _resolve_csv_path(path):
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        target_name = os.path.basename(path)
        for root, _dirs, files in os.walk(path):
            if target_name in files:
                return os.path.join(root, target_name)
        raise FileNotFoundError(
            f'{path} is a directory but contains no {target_name} file inside it.')
    raise FileNotFoundError(f'{path} does not exist.')


_dir_cache = {}
def _resolve_path(p):
    if os.path.exists(p):
        return p
    d, name = os.path.dirname(p), os.path.basename(p)
    lut = _dir_cache.get(d)
    if lut is None:
        lut = {n.lower(): n for n in os.listdir(d)} if os.path.isdir(d) else {}
        _dir_cache[d] = lut
    hit = lut.get(name.lower())
    return os.path.join(d, hit) if hit else None


# ── Volume Index Builder ──────────────────────────────────────────────────────
def build_volume_index(split_df):
    vol_index = {}
    for vid, sub in split_df.groupby('volume_id'):
        vol_index[vid] = sub.sort_values('bscan').reset_index(drop=True)
    return vol_index


# ── PyTorch Dataset Classes ───────────────────────────────────────────────────
class LabeledOCTDataset(Dataset):
    def __init__(self, df, transform):
        self.filepaths = df['filepath'].tolist()
        self.labels    = [CLASS2IDX[l] for l in df['label'].tolist()]
        self.transform = transform

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img = Image.open(self.filepaths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


class EvalOCTDataset(Dataset):
    def __init__(self, df):
        self.filepaths = df['filepath'].tolist()
        self.labels    = [CLASS2IDX[l] for l in df['label'].tolist()]

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img = Image.open(self.filepaths[idx]).convert('RGB')
        return eval_transform(img), self.labels[idx]


def _get_window_filepaths(vol_index, volume_id, bscan_pos, window=WINDOW):
    sub = vol_index[volume_id]
    n = len(sub)
    half = window // 2
    paths, pad = [], []
    for offset in range(-half, half + 1):
        pos = bscan_pos + offset
        if 0 <= pos < n:
            paths.append(sub['filepath'].iloc[pos])
            pad.append(False)
        else:
            paths.append(None)
            pad.append(True)
    return paths, pad


class VolumeSequenceDataset(Dataset):
    def __init__(self, df, vol_index, window=WINDOW, use_graph_smoothing=USE_GRAPH_SMOOTHING):
        self.df = df.reset_index(drop=True)
        self.vol_index = vol_index
        self.window = window
        self.use_graph_smoothing = use_graph_smoothing
        self._bscan_pos = {}
        for vid, sub in vol_index.items():
            for pos, fp in enumerate(sub['filepath'].tolist()):
                self._bscan_pos[fp] = (vid, pos)
        self.filepaths  = df['filepath'].tolist()
        self.true_label = [CLASS2IDX[l] for l in df['label'].tolist()]

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        fp = self.filepaths[idx]
        img = Image.open(fp).convert('RGB')
        weak = weak_transform(img)
        strong = strong_transform(img)
        strong2 = strong_transform(img) if self.use_graph_smoothing else strong

        vid, pos = self._bscan_pos[fp]
        nb_paths, pad = _get_window_filepaths(self.vol_index, vid, pos, self.window)
        nb_tensors = []
        for p in nb_paths:
            if p is None:
                nb_tensors.append(torch.zeros(3, IMG_SIZE, IMG_SIZE))
            else:
                nb_img = Image.open(p).convert('RGB')
                nb_tensors.append(weak_transform(nb_img))
        window_stack = torch.stack(nb_tensors, dim=0)
        pad_mask = torch.tensor(pad, dtype=torch.bool)

        return (weak, strong, strong2, window_stack, pad_mask), self.true_label[idx]


# ── Data Loader & Split Factory ───────────────────────────────────────────────
def load_and_split_data(csv_path=None, img_root=None, local_mode=False,
                        train_ratio=TRAIN_RATIO, val_heldout_ratio=VAL_HELDOUT_RATIO,
                        calib_ratio=CALIB_RATIO, seed=SEED):
    if csv_path is None:
        csv_path = DEFAULT_LOCAL_CSV if local_mode else DEFAULT_KAGGLE_CSV
    if img_root is None:
        img_root = DEFAULT_LOCAL_IMG if local_mode else DEFAULT_KAGGLE_IMG

    csv_path = _resolve_csv_path(csv_path)
    print(f'Loading data from resolved CSV path: {csv_path}')

    raw = pd.read_csv(csv_path)
    raw['label']     = raw['Label'].str.upper()
    raw['filepath']  = raw['Directory'].apply(lambda d: os.path.join(img_root, d))
    raw['patient']   = raw['Patient ID'].astype(str)
    raw['volume_id'] = (raw['Patient ID'].astype(str) + '_' +
                        raw['Eye'].astype(str) + '_' +
                        raw['Class'].astype(str))
    raw['bscan']     = raw['B-scan'].astype(int)

    df = raw[['filepath', 'label', 'patient', 'volume_id', 'bscan']].reset_index(drop=True)
    df['filepath'] = df['filepath'].map(_resolve_path)
    df = df[df['filepath'].notna()].reset_index(drop=True)
    assert len(df) > 0, f'All image files failed to load/resolve from root: {img_root}'

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tv_idx, test_idx = next(gss1.split(df, groups=df['patient']))
    train_val_df = df.iloc[tv_idx].reset_index(drop=True)
    test_df      = df.iloc[test_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_heldout_ratio, random_state=seed)
    tr_idx, held_idx = next(gss2.split(train_val_df, groups=train_val_df['patient']))
    train_pool_df = train_val_df.iloc[tr_idx].reset_index(drop=True)
    heldout_df    = train_val_df.iloc[held_idx].reset_index(drop=True)

    gss3 = GroupShuffleSplit(n_splits=1, test_size=calib_ratio, random_state=seed)
    val_idx, calib_idx = next(gss3.split(heldout_df, groups=heldout_df['patient']))
    val_df   = heldout_df.iloc[val_idx].reset_index(drop=True)
    calib_df = heldout_df.iloc[calib_idx].reset_index(drop=True)

    gss4 = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    lab_idx, unlab_idx = next(gss4.split(train_pool_df, groups=train_pool_df['patient']))
    labeled_df   = train_pool_df.iloc[lab_idx].reset_index(drop=True)
    unlabeled_df = train_pool_df.iloc[unlab_idx].reset_index(drop=True)

    # Disjointness check
    splits = {'labeled': labeled_df, 'unlabeled': unlabeled_df, 'val': val_df,
              'calib': calib_df, 'test': test_df}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = set(splits[a]['patient']) & set(splits[b]['patient'])
            assert not overlap, f'Patient leakage between {a} and {b}: {overlap}'

    return labeled_df, unlabeled_df, val_df, calib_df, test_df


def build_dataloaders(labeled_df, unlabeled_df, val_df, calib_df, test_df,
                      batch_size_labeled=BATCH_SIZE_LABELED, mu=MU,
                      num_workers=NUM_WORKERS, window=WINDOW,
                      use_graph_smoothing=USE_GRAPH_SMOOTHING):
    labeled_vol_index   = build_volume_index(labeled_df)
    unlabeled_vol_index = build_volume_index(unlabeled_df)
    val_vol_index       = build_volume_index(val_df)
    calib_vol_index      = build_volume_index(calib_df)
    test_vol_index       = build_volume_index(test_df)

    labeled_ds      = LabeledOCTDataset(labeled_df, weak_transform)
    labeled_eval_ds = LabeledOCTDataset(labeled_df, eval_transform)
    unlabeled_ds    = VolumeSequenceDataset(unlabeled_df, unlabeled_vol_index,
                                            window=window, use_graph_smoothing=use_graph_smoothing)
    val_ds          = EvalOCTDataset(val_df)
    calib_ds        = EvalOCTDataset(calib_df)
    test_ds         = EvalOCTDataset(test_df)

    unlabeled_batch = int(batch_size_labeled * mu)

    loaders = {
        'labeled': DataLoader(labeled_ds, sampler=RandomSampler(labeled_ds),
                              batch_size=batch_size_labeled, num_workers=num_workers,
                              drop_last=True, persistent_workers=(num_workers > 0)),
        'labeled_eval': DataLoader(labeled_eval_ds, sampler=SequentialSampler(labeled_eval_ds),
                                    batch_size=batch_size_labeled, num_workers=num_workers),
        'unlabeled': DataLoader(unlabeled_ds, sampler=RandomSampler(unlabeled_ds),
                                batch_size=unlabeled_batch, num_workers=num_workers,
                                drop_last=True, persistent_workers=(num_workers > 0)),
        'val': DataLoader(val_ds, sampler=SequentialSampler(val_ds),
                          batch_size=batch_size_labeled, num_workers=num_workers),
        'calib': DataLoader(calib_ds, sampler=SequentialSampler(calib_ds),
                            batch_size=batch_size_labeled, num_workers=num_workers),
        'test': DataLoader(test_ds, sampler=SequentialSampler(test_ds),
                           batch_size=batch_size_labeled, num_workers=num_workers),
    }

    vol_indices = {
        'labeled': labeled_vol_index,
        'unlabeled': unlabeled_vol_index,
        'val': val_vol_index,
        'calib': calib_vol_index,
        'test': test_vol_index,
    }

    return loaders, vol_indices
