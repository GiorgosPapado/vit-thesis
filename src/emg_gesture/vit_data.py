"""Data side of ``train_vit``: the augmenting dataset, split + loader construction and the split fingerprint.

Nothing here imports torch at module level.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .augment import augment_data
from .data import (
    INPUT_REPRS,
    EMGDataset,
    channel_stats,
    check_expected_channels,
    extract_group_from_filename,
    extract_label_from_filename,
    image_input_report,
    list_mat_files,
    remap_labels,
    split_files_info,
)
from .runs import resolve_split
from .seed import data_generator, seed_worker

log = logging.getLogger("emg_gesture")


def split_fingerprint(train_files, val_files, test_files) -> str:
    """sha256 of the ordered train/val/test file basenames (no directories, so it is portable across machines).

    Stored in ``last.pth`` and compared on resume: equal counts are not enough to prove that the same files
    are in the same split (a different sklearn version or data directory can change it).
    """
    names = [[Path(f).name for f in part] for part in (train_files, val_files, test_files)]
    return hashlib.sha256(json.dumps(names).encode("utf8")).hexdigest()


class AugmentedDataset:
    """Applies :func:`augment_data` to a dataset with a seeded Generator.

    The Generator is keyed on (seed, epoch, worker id, worker torch seed) so noise differs between workers
    and between epochs (call :meth:`set_epoch` before each epoch; DataLoader workers are re-created per epoch
    and get a fresh torch seed, which is mixed in as well) yet stays reproducible for a given seed.
    """

    def __init__(self, base, seed: int, noise_factor=0.05, scale_factor=0.1):
        self.base, self.seed = base, seed
        self.noise_factor, self.scale_factor = noise_factor, scale_factor
        self.epoch = 0
        self._rng, self._key = None, None

    def __len__(self):
        return len(self.base)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _worker_context(self):
        """(worker id, worker torch seed) or (None, None) in the main process."""
        import torch

        info = torch.utils.data.get_worker_info()
        if info is None:
            return None, None
        return info.id, torch.initial_seed()

    def _get_rng(self):
        wid, wseed = self._worker_context()
        key = (self.epoch, wid, wseed)
        if self._rng is None or key != self._key:
            entropy = [self.seed, self.epoch]
            if wid is not None:
                entropy += [wid + 1, int(wseed) % 2**32]
            self._rng, self._key = np.random.default_rng(entropy), key
        return self._rng

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return augment_data(x, self._get_rng(), self.noise_factor, self.scale_factor).astype(np.float32), y


@dataclass
class VitData:
    """Everything ``run_vit`` needs from the data side: loaders, label bookkeeping and split reports."""

    train_loader: Any
    val_loader: Any
    test_loader: Any
    classes: Any
    n_classes: int
    labels: Any
    train_idx: Any
    val_idx: Any
    test_idx: Any
    split_info: Any
    vit_input: dict
    model_cfg: dict
    forced_reason: str | None
    split_sha256: str


def _warn_if_truncated(vit_input: dict, decimate: int) -> None:
    if not vit_input["truncated"]:
        return
    hint = ("Set model.decimate=2 to cover the whole window." if decimate == 1
            else f"model.decimate={decimate} is not enough for this channel count; raise it.")
    log.warning("ViT input truncation: the %s (time, channels) window has %d values (%d after decimate=%d) "
                "but the image holds %d; only the first %.1f%% (%d time samples) reach the ViT, while the "
                "SVM sees the full window. %s",
                vit_input["window_shape_time_channels"], vit_input["window_values"],
                vit_input["input_values"], decimate, vit_input["image_values"],
                100 * vit_input["retained_fraction"], vit_input["retained_time_samples"], hint)


def prepare_data(cfg: dict) -> VitData:
    """Resolve the split, build the datasets and the three loaders. Mutates ``cfg`` (forced split)."""
    from torch.utils.data import DataLoader

    seed = int(cfg["seed"])
    task, label_kind = cfg["task"], cfg["label"]
    forced_reason = resolve_split(cfg, task)
    if not float(cfg.get("val_size", 0)) > 0:
        raise ValueError("val_size must be > 0: the checkpoint is selected on a validation split")

    files = list_mat_files(cfg["data_dir"])
    if not files:
        raise FileNotFoundError(f"no .mat files under {cfg['data_dir']!r}")
    check_expected_channels(files[0], cfg.get("expected_channels"))
    parse = extract_label_from_filename if label_kind == "gesture" else extract_group_from_filename
    raw = [parse(f) for f in files]
    if any(v is None for v in raw):
        raise ValueError(f"could not parse a {label_kind} label from every filename")
    labels, classes = remap_labels(raw)
    n_classes = len(classes)
    if cfg.get("n_classes") not in (None, n_classes):
        log.warning("config n_classes=%s but %d distinct labels found in %s", cfg["n_classes"], n_classes,
                    cfg["data_dir"])

    train_idx, val_idx, test_idx, split_info = split_files_info(
        files, labels, mode=cfg["split"], test_size=cfg["test_size"], val_size=cfg["val_size"], seed=seed,
        stratify=cfg.get("stratify", True), train_sessions=cfg.get("train_sessions", (1, 2)),
        test_sessions=cfg.get("test_sessions", (3,)), val_sessions=cfg.get("val_sessions"))
    if len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError("validation or test split is empty; add data or adjust test_size/val_size")

    def pick(idx):
        return [files[i] for i in idx], labels[idx]

    (train_f, train_y), (val_f, val_y), (test_f, test_y) = pick(train_idx), pick(val_idx), pick(test_idx)

    model_cfg = dict(cfg.get("model") or {})
    size = int(model_cfg.get("image_size", 224))
    image_shape = (3, size, size)
    tl = int(cfg["target_length"])
    input_repr = model_cfg.get("input_repr", "flatten")
    if input_repr not in INPUT_REPRS:
        raise ValueError(f"model.input_repr must be one of {INPUT_REPRS}, got {input_repr!r}")
    spec = model_cfg.get("spectrogram")
    raw_decimate = model_cfg.get("decimate", 1)
    decimate = int(raw_decimate)
    if decimate != raw_decimate or decimate < 1:
        raise ValueError(f"model.decimate must be an integer >= 1, got {raw_decimate!r}")
    vit_input = image_input_report(train_f[0], tl, image_shape, input_repr, spec, decimate, cfg.get("fs"))
    _warn_if_truncated(vit_input, decimate)
    # per-channel (per-plane for spectrogram), train files only
    stats = channel_stats(train_f, tl, image_shape, input_repr=input_repr, spectrogram=spec, decimate=decimate)

    def make_ds(f, y):
        return EMGDataset(f, y, tl, norm_stats=stats, image_shape=image_shape,
                          input_repr=input_repr, spectrogram=spec, decimate=decimate)

    train_ds = make_ds(train_f, train_y)
    acfg = cfg.get("augment") or {}
    if acfg.get("enabled"):
        train_ds = AugmentedDataset(train_ds, seed, acfg.get("noise_factor", 0.05), acfg.get("scale_factor", 0.1))
    tcfg = cfg["train"]
    bs, nw = int(tcfg["batch_size"]), int(tcfg.get("num_workers", 0))
    kw = {"num_workers": nw, "worker_init_fn": seed_worker}
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=data_generator(seed), **kw)
    val_loader = DataLoader(make_ds(val_f, val_y), batch_size=bs, shuffle=False, **kw)
    test_loader = DataLoader(make_ds(test_f, test_y), batch_size=bs, shuffle=False, **kw)
    return VitData(train_loader, val_loader, test_loader, classes, n_classes, labels, train_idx, val_idx, test_idx,
                   split_info, vit_input, model_cfg, forced_reason, split_fingerprint(train_f, val_f, test_f))
