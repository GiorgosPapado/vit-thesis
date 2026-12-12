"""Crash-safe training state for ``train_vit``: atomic writes, RNG capture/restore and ``last.pth``.

Nothing here imports torch at module level. Every file is written to a ``.tmp`` sibling, flushed and fsynced,
then moved over the target with ``os.replace``, so a crash leaves either the old file or the new one, never a
torn one. ``last.pth`` loads with ``torch.load(weights_only=True)``: RNG state is stored as tensors, ints,
floats and lists only (no numpy objects).

Crash consistency per epoch (see ``train_vit.fit``): history.csv row, then the new best weights staged to
``best_model.pth.epoch<N>.tmp``, then ``last.pth``, then the staged weights are committed over
``best_model.pth``. :func:`recover_best` settles a crash between the last two steps on resume.
"""

from __future__ import annotations

import contextlib
import csv
import logging
import os
import random
from pathlib import Path

import numpy as np

log = logging.getLogger("emg_gesture")

LAST_VERSION = 1
_REQUIRED = (
    "version",
    "model",
    "optimizer",
    "scheduler",
    "epoch",
    "best_val",
    "best_loss",
    "best_epoch",
    "history",
    "rng",
    "meta",
)


def _sibling(path, suffix: str) -> Path:
    path = Path(path)
    return path.with_name(path.name + suffix)


def staged_path(path, tag="") -> Path:
    """Temp path for ``path``; ``tag`` (e.g. ``epoch7``) keeps staged writes from different epochs apart."""
    return _sibling(path, f".{tag}.tmp" if tag else ".tmp")


@contextlib.contextmanager
def _discard_on_error(tmp: Path):
    """Remove the partial temp file if the body fails, so a failed write leaves no ``.tmp`` behind."""
    try:
        yield
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def stage_save(obj, path, tag="") -> Path:
    """Write ``obj`` to the staged temp path (flushed and fsynced) and return it; ``path`` is not touched."""
    import torch

    tmp = staged_path(path, tag)
    with _discard_on_error(tmp), open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    return tmp


def atomic_save(obj, path) -> None:
    """``torch.save`` that never leaves a torn file: tmp + fsync + ``os.replace``."""
    tmp = stage_save(obj, path)
    with _discard_on_error(tmp):
        os.replace(tmp, path)


def rng_state(generator=None, cuda: bool = False) -> dict:
    """Snapshot python, numpy, torch-CPU, (optionally) CUDA and DataLoader-generator RNG as plain data."""
    import torch

    py_version, py_state, py_gauss = random.getstate()
    _, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": {"version": int(py_version), "state": [int(v) for v in py_state], "gauss": py_gauss},
        "numpy": {
            "keys": torch.from_numpy(keys.astype(np.int64)),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if cuda and torch.cuda.is_available() else None,
        "generator": generator.get_state() if generator is not None else None,
    }


def restore_rng(state: dict, generator=None) -> None:
    """Inverse of :func:`rng_state`."""
    import torch

    py = state["python"]
    random.setstate((py["version"], tuple(py["state"]), py["gauss"]))
    nump = state["numpy"]
    np.random.set_state(
        ("MT19937", nump["keys"].numpy().astype(np.uint32), nump["pos"], nump["has_gauss"], nump["cached_gaussian"])
    )
    torch.set_rng_state(state["torch"])
    cuda = state.get("cuda")
    if cuda is not None:
        if torch.cuda.is_available() and torch.cuda.device_count() == len(cuda):
            torch.cuda.set_rng_state_all(cuda)
        else:
            have = torch.cuda.device_count() if torch.cuda.is_available() else 0
            log.warning(
                "checkpoint holds CUDA RNG state for %d device(s) but %d are available; not restored", len(cuda), have
            )
    if generator is not None and state.get("generator") is not None:
        generator.set_state(state["generator"])


def save_last(path, state: dict) -> None:
    """Atomically write the full training state (``state`` is built by ``train_vit.fit``)."""
    atomic_save({**state, "version": LAST_VERSION}, path)


def load_last(path) -> dict:
    """Load ``last.pth`` with ``weights_only=True`` on the CPU and check that it is complete and known."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    missing = [k for k in _REQUIRED if k not in ckpt]
    if missing or ckpt["version"] != LAST_VERSION:
        raise ValueError(f"{path} is not a usable last.pth (version {ckpt.get('version')!r}, missing {missing})")
    return ckpt


def recover_best(best_path, ckpt: dict) -> None:
    """Settle staged best weights left by a crash, using the epoch recorded in ``last.pth``.

    ``best_model.pth.epoch<N>.tmp`` holds the best weights of epoch N, staged before ``last.pth`` was saved.
    If ``last.pth`` records epoch N as both its last and its best epoch, the crash fell between saving
    ``last.pth`` and committing: finish the move. Every other staged file belongs to an epoch that will be
    repeated (``last.pth`` is older) and is dropped.
    """
    best_path = Path(best_path)
    epoch = int(ckpt["epoch"])
    mine = staged_path(best_path, f"epoch{epoch}")
    if ckpt["best_epoch"] == epoch and mine.exists():
        os.replace(mine, best_path)
        log.info("recovered best_model.pth for epoch %d from a staged write", epoch)
    for stale in best_path.parent.glob(f"{best_path.name}.epoch*.tmp"):
        stale.unlink()


def rewrite_history(path, rows) -> None:
    """Atomically replace ``history.csv`` with ``rows`` (on resume: truncates it to the checkpoint epoch).

    With no rows the file is removed instead (``append_history`` writes the header again on the next row).
    """
    if not rows:
        Path(path).unlink(missing_ok=True)
        return
    tmp = staged_path(path)
    with _discard_on_error(tmp):
        with open(tmp, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


def append_history(path, row: dict) -> None:
    """Append one epoch row (header on first write), flushed and fsynced before returning."""
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())
