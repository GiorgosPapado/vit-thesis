"""ViT training (Google pretrained fine-tune / small ViT from scratch); needs torch + transformers.

Mirrors ``vit_google_10gest.ipynb`` and ``vit_train_from_scratch_10gest.ipynb``. Per epoch: mean train
loss over batches, train accuracy over the epoch, mean per-batch validation loss, validation accuracy.
The checkpoint is chosen on VALIDATION accuracy (ties: lower validation loss); the test set is evaluated
exactly once, after training, with that checkpoint.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .checkpoint import (
    append_history,
    load_last,
    recover_best,
    restore_rng,
    rewrite_history,
    rng_state,
    save_last,
    stage_save,
    staged_path,
)
from .data import split_report
from .evaluate import report_eval
from .runs import unique_run_dir
from .seed import set_seed
from .tracking import Tracker
from .vit_data import prepare_data
from .vit_model import build_vit, device_info, make_preprocessor, model_revision, resolve_device
from .vit_outputs import write_outputs

log = logging.getLogger("emg_gesture")

PRECISIONS = ("auto", "fp32", "bf16")


def _native_bf16(torch, device) -> bool:
    """Native bf16 support only: pre-Ampere GPUs can emulate bf16, which is slow, so it does not count."""
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:  # older torch without the kwarg
        return torch.cuda.get_device_capability(device)[0] >= 8


def resolve_precision(name, device) -> str:
    """Resolve ``train.precision`` (auto | fp32 | bf16) to ``"fp32"`` or ``"bf16"`` for ``device``.

    auto: bf16 on CUDA when the GPU supports it natively (no emulation), else fp32. Explicit bf16 on CPU or on a GPU
    without bf16 support raises (nothing is silently downgraded). bf16 means autocast only: the weights and
    the optimizer stay fp32, and no GradScaler is needed (bf16 has the fp32 exponent range).
    """
    import torch

    name = "auto" if name is None else str(name)
    if name not in PRECISIONS:
        raise ValueError(f"train.precision must be one of {PRECISIONS}, got {name!r}")
    supported = device.type == "cuda" and _native_bf16(torch, device)
    if name == "bf16" and not supported:
        where = "on CPU" if device.type != "cuda" else "on this GPU (no bf16 support)"
        raise ValueError(
            f"train.precision=bf16 is not available {where}: set train.precision to auto or fp32, "
            "or run on a bf16-capable CUDA GPU (device=cuda)"
        )
    return "bf16" if name == "bf16" or (name == "auto" and supported) else "fp32"


def _autocast(device, precision: str):
    """Autocast context for the forward pass and loss; a no-op for fp32."""
    import torch

    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16")


def _start_epoch_clock(device) -> float:
    import torch

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def _epoch_cost(device, t0: float) -> dict:
    """``epoch_time_s``, ``peak_mem_mb`` (peak allocated CUDA memory since the epoch start) and
    ``peak_reserved_mb`` (peak reserved, which is what decides an OOM); both empty on CPU."""
    import torch

    cuda = device.type == "cuda"
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else ""
    reserved = torch.cuda.max_memory_reserved(device) / 2**20 if cuda else ""
    return {"epoch_time_s": time.perf_counter() - t0, "peak_mem_mb": peak, "peak_reserved_mb": reserved}


def warmup_cosine_lambda(warmup: int, max_steps: int, eta_min: float = 0.0, base_lr: float = 1.0):
    """LR multiplier equal to the notebook's WarmupCosineAnnealingScheduler (indexed by scheduler step).

    Inside ``max_steps`` this reproduces the notebooks. The notebooks counted epochs as optimiser steps
    (scheduler.step() per batch, warmup/max given in epochs), so with enough batches per epoch they ran
    past ``max_steps``; here the step is clamped and the LR stays at the floor (``eta_min``) afterwards.
    """
    ratio = eta_min / base_lr
    max_steps = max(int(max_steps), 1)
    warmup = min(max(int(warmup), 0), max_steps)  # warmup >= max_steps: ramp only, no division by zero

    def f(step: int) -> float:
        if step >= max_steps:  # clamped: the LR stays at the floor once the schedule is over
            return ratio
        if step < warmup:
            return (step + 1) / warmup
        cos = 0.5 * (1 + math.cos((step - warmup) * math.pi / (max_steps - warmup)))
        return ratio + (1 - ratio) * cos

    return f


def scheduler_plan(scfg: dict, epochs: int, steps_per_epoch: int, base_lr: float) -> dict:
    """Resolve the scratch warmup+cosine schedule to a lambda plus a description for metrics.json.

    Default (``legacy_epoch_units: false``): real optimiser steps, ``total = epochs * steps_per_epoch``,
    ``warmup = warmup_epochs * steps_per_epoch`` (``max_epochs`` is ignored). Floor ratio is
    ``eta_min_ratio`` if given, else ``eta_min / lr``, else 0. The LR applied to the last optimiser step is
    already > floor; the floor (0 by default) is reached only by the final scheduler.step() after training.
    ``legacy_epoch_units: true``: warmup_epochs/max_epochs are used as step counts (thesis behaviour).
    """
    legacy = bool(scfg.get("legacy_epoch_units", False))
    if scfg.get("eta_min_ratio") is not None:
        eta_min = float(scfg["eta_min_ratio"]) * base_lr
    else:
        eta_min = float(scfg.get("eta_min", 0.0))
    if legacy:
        warmup, total = int(scfg["warmup_epochs"]), int(scfg["max_epochs"])
    else:
        warmup, total = int(scfg["warmup_epochs"]) * steps_per_epoch, int(epochs) * steps_per_epoch
    return {
        "fn": warmup_cosine_lambda(warmup, total, eta_min, base_lr),
        "info": {
            "mode": "legacy_epoch_units" if legacy else "optimiser_steps",
            "warmup_steps": warmup,
            "total_steps": total,
            "steps_per_epoch": steps_per_epoch,
            "eta_min": eta_min,
        },
    }


def is_better(val_acc, val_loss, best_acc, best_loss) -> bool:
    """Checkpoint selection: higher validation accuracy; ties are broken by strictly lower validation loss."""
    return val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss)


def _batch_stats(logits, targets, loss):
    return float(loss.item()), int((logits.argmax(1) == targets).sum().item()), int(targets.size(0))


def predict(model, loader, device, preprocess, precision="fp32"):
    """Return (y_true, y_pred) numpy arrays over ``loader`` (autocast when ``precision`` is bf16)."""
    import torch

    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            with _autocast(device, precision):
                logits = model(pixel_values=preprocess(x.to(device))).logits
            ps.append(logits.argmax(1).cpu().numpy())
            ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def _make_optimizer_and_scheduler(model, tcfg: dict, steps_per_epoch: int):
    """AdamW plus the optional per-batch warmup-cosine LambdaLR (``None`` when no scheduler is configured)."""
    import torch

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        eps=float(tcfg.get("eps", 1e-8)),
    )
    scfg = tcfg.get("scheduler")
    scheduler = None
    if scfg:
        if scfg.get("name") != "warmup_cosine":
            raise ValueError("scheduler.name must be 'warmup_cosine'")
        plan = scheduler_plan(scfg, int(tcfg["epochs"]), steps_per_epoch, float(tcfg["lr"]))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, plan["fn"])
    return optimizer, scheduler


@dataclass
class _Trainer:
    """What one epoch needs besides the data: the single-device model, optimizer, scheduler, loss and settings."""

    model: object
    optimizer: object
    scheduler: object  # None when no scheduler is configured
    criterion: object
    device: object
    preprocess: object
    clip: float | None = None
    precision: str = "fp32"


def _train_one_epoch(tr: _Trainer, loader):
    """One training epoch; returns (mean batch loss, accuracy over the epoch)."""
    import torch

    tr.model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(tr.device), y.to(tr.device)
        with _autocast(tr.device, tr.precision):
            logits = tr.model(pixel_values=tr.preprocess(x)).logits
            loss = tr.criterion(logits, y)
        tr.optimizer.zero_grad()
        loss.backward()
        if tr.clip:
            torch.nn.utils.clip_grad_norm_(tr.model.parameters(), float(tr.clip))
        tr.optimizer.step()
        if tr.scheduler is not None:
            tr.scheduler.step()  # per batch, as in the scratch notebook
        lo, c, n = _batch_stats(logits, y, loss)
        loss_sum, correct, total = loss_sum + lo, correct + c, total + n
    return loss_sum / len(loader), correct / total


def _evaluate_epoch(tr: _Trainer, loader):
    """Validation pass; returns (mean per-batch loss, accuracy)."""
    import torch

    tr.model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(tr.device), y.to(tr.device)
            with _autocast(tr.device, tr.precision):
                logits = tr.model(pixel_values=tr.preprocess(x)).logits
                loss = tr.criterion(logits, y)  # loss of THIS batch
            lo, c, n = _batch_stats(logits, y, loss)
            loss_sum, correct, total = loss_sum + lo, correct + c, total + n
    return loss_sum / len(loader), correct / total


class ResumeError(ValueError):
    """A run directory cannot be resumed: finished, unreadable checkpoint, or it does not match this run."""


@dataclass
class FitContext:
    """Crash-safety wiring for :func:`fit`. The default is inert: only ``best_path`` is written."""

    tracker: Tracker = field(default_factory=Tracker)
    last_path: Path | None = None  # last.pth, rewritten atomically after every epoch
    history_path: Path | None = None  # history.csv, one row appended (and fsynced) per epoch
    resume: dict | None = None  # a loaded last.pth (checkpoint.load_last): continue after its epoch
    meta: dict = field(default_factory=dict)  # stored in last.pth; run_vit compares it on resume
    precision: str = "fp32"  # resolved train.precision ("fp32" | "bf16", see resolve_precision)


@dataclass
class _Progress:
    """Loop state that is saved in last.pth and restored on resume."""

    history: list = field(default_factory=list)
    best_val: float = -1.0
    best_loss: float = math.inf
    best_epoch: int = -1
    epoch: int = 0  # epochs finished


_COST_COLUMNS = ("epoch_time_s", "peak_mem_mb", "peak_reserved_mb")


def early_stopping_patience(tcfg: dict):
    """``train.early_stopping.patience``: ``None`` (the default) = off, else an integer >= 1."""
    raw = (tcfg.get("early_stopping") or {}).get("patience")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(f"train.early_stopping.patience must be null or an integer >= 1, got {raw!r}")
    return raw


def _should_stop(prog: _Progress, patience) -> bool:
    """Stop after ``patience`` finished epochs without an ``is_better`` improvement. Derived from ``best_epoch``
    (not stored), so a resumed run, including one resumed after the stopping epoch, decides the same."""
    return patience is not None and prog.epoch > 0 and prog.epoch - prog.best_epoch >= patience


def _snapshot(model, optimizer, scheduler, prog: _Progress, generator, device, meta: dict) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": prog.epoch,
        "best_val": prog.best_val,
        "best_loss": prog.best_loss,
        "best_epoch": prog.best_epoch,
        "history": prog.history,
        "rng": rng_state(generator, device.type == "cuda"),
        "meta": meta,
    }


def _restore(ckpt: dict, model, optimizer, scheduler, generator) -> _Progress:
    """Load model, optimizer, scheduler and RNG state from a ``last.pth`` dict; return the loop state."""
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None:
        if ckpt["scheduler"] is None:
            raise ValueError("last.pth holds no scheduler state but the config has a scheduler")
        scheduler.load_state_dict(ckpt["scheduler"])
    restore_rng(ckpt["rng"], generator)
    history = [{**r, **{k: r.get(k, "") for k in _COST_COLUMNS}} for r in ckpt["history"]]  # older rows: empty
    return _Progress(
        history, float(ckpt["best_val"]), float(ckpt["best_loss"]), int(ckpt["best_epoch"]), int(ckpt["epoch"])
    )


def fit(model, train_loader, val_loader, tcfg: dict, device, preprocess, best_path, ctx: FitContext | None = None):
    """Train; save the best-validation-accuracy state_dict to ``best_path``. Returns (history, best_epoch).

    The test set is never seen here. With ``ctx`` (see :class:`FitContext`) every finished epoch appends a
    history row and rewrites ``last.pth`` atomically; ``ctx.resume`` continues a crashed run. Order inside an
    epoch, so that a crash at any point resumes consistently: history row, staged best weights, last.pth,
    then the staged weights replace ``best_model.pth`` (see ``checkpoint.recover_best``).
    ``train.early_stopping.patience`` (null = off) ends the loop early; the caller sees fewer history rows
    than ``train.epochs``.
    """
    import torch

    ctx = ctx or FitContext()
    patience = early_stopping_patience(tcfg)
    optimizer, scheduler = _make_optimizer_and_scheduler(model, tcfg, len(train_loader))
    model.to(device)  # single device: DataParallel is not used (the device is pinned, see resolve_device)
    tr = _Trainer(
        model,
        optimizer,
        scheduler,
        torch.nn.CrossEntropyLoss(),
        device,
        preprocess,
        tcfg.get("grad_clip"),
        ctx.precision,
    )
    generator = getattr(train_loader, "generator", None)
    prog = _Progress()
    if ctx.resume is not None:
        try:
            prog = _restore(ctx.resume, model, optimizer, scheduler, generator)
        except (RuntimeError, ValueError, KeyError) as e:
            raise ResumeError(f"last.pth does not fit this model or config ({type(e).__name__}: {e})") from e
        log.info("resuming after epoch %d/%s", prog.epoch, tcfg["epochs"])
        if ctx.history_path is not None:
            rewrite_history(ctx.history_path, prog.history)  # drops rows of an epoch that was not checkpointed
    for epoch in range(prog.epoch, int(tcfg["epochs"])):
        if _should_stop(prog, patience):  # resumed at (or after) the stopping epoch: go straight to evaluation
            break
        if hasattr(getattr(train_loader, "dataset", None), "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        t0 = _start_epoch_clock(device)
        train_loss, train_acc = _train_one_epoch(tr, train_loader)
        val_loss, val_acc = _evaluate_epoch(tr, val_loader)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
            **_epoch_cost(device, t0),
        }
        prog.history.append(row)
        prog.epoch = epoch + 1
        ctx.tracker.log_metrics({k: v for k, v in row.items() if k != "epoch" and v != ""}, step=epoch)
        log.info(
            "epoch %d/%s train %.4f/%.4f val %.4f/%.4f",
            epoch + 1,
            tcfg["epochs"],
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )
        staged = None
        if is_better(val_acc, val_loss, prog.best_val, prog.best_loss):
            prog.best_val, prog.best_loss, prog.best_epoch = val_acc, val_loss, epoch + 1
            staged = stage_save(model.state_dict(), best_path, f"epoch{epoch + 1}")
        if ctx.history_path is not None:
            append_history(ctx.history_path, row)
        if ctx.last_path is not None:
            save_last(ctx.last_path, _snapshot(model, optimizer, scheduler, prog, generator, device, ctx.meta))
        if staged is not None:
            os.replace(staged, best_path)
        if _should_stop(prog, patience):
            log.info(
                "early stopping after epoch %d: no improvement since epoch %d (patience %d)",
                prog.epoch,
                prog.best_epoch,
                patience,
            )
            break
    return prog.history, prog.best_epoch


_RESUME_KEYS = ("mode", "task")
_RESUME_DATA_KEYS = ("n_train", "n_val", "n_test", "n_classes", "split_sha256")


def _check_resume_meta(old: dict, new: dict, keys) -> None:
    diff = []
    for k in keys:
        if old.get(k) == new.get(k):
            continue
        if k == "split_sha256":
            diff.append(
                "split_sha256: the train/val/test file lists differ from the ones the checkpoint was made "
                "with (different data files or a different split)"
            )
        else:
            diff.append(f"{k}: checkpoint has {old.get(k)!r}, this run has {new.get(k)!r}")
    if diff:
        raise ResumeError("the run does not match its checkpoint (" + "; ".join(diff) + ")")


def _check_resume_precision(old: dict, precision: str) -> None:
    """Resuming under another precision changes the numerics; checkpoints without the key are tolerated."""
    was = old.get("precision")
    if was is not None and was != precision:
        raise ResumeError(
            f"the run does not match its checkpoint (precision: checkpoint has {was!r}, this machine resolved "
            f"{precision!r}). train.precision=auto is resolved per machine, so resuming on different hardware "
            "changes the numerics; resume on the same kind of GPU as the original run (precision cannot be "
            "overridden for a resume)"
        )


def _check_resume_revision(old: dict, revision) -> None:
    """The processor mean/std come from ``model.revision``: a changed pin would silently mismatch the stored
    weights. Checkpoints without the key are tolerated, with a warning."""
    if "model_revision" not in old:
        log.warning("the checkpoint has no model_revision: cannot verify that model.revision (%r) matches it", revision)
        return
    if old["model_revision"] != revision:
        raise ResumeError(
            f"the run does not match its checkpoint (model_revision: checkpoint has {old['model_revision']!r}, "
            f"this run has {revision!r}); model.revision cannot be changed for a resume"
        )


def _load_resume(resume_dir, mode: str, task: str, epochs: int) -> dict:
    """Validate a run directory for resuming and return its loaded ``last.pth``. Changes nothing on disk."""
    run_dir = Path(resume_dir)
    if (run_dir / "metrics.json").exists():
        raise ResumeError(f"{run_dir} already has metrics.json: the run finished, there is nothing to resume")
    last = run_dir / "last.pth"
    if not last.is_file():
        raise ResumeError(f"no last.pth in {run_dir}: nothing to resume")
    try:
        ckpt = load_last(last)
    except Exception as e:  # torch.load raises many types for a truncated or corrupt file
        raise ResumeError(f"{last} is unreadable or not a usable checkpoint ({type(e).__name__}: {e})") from e
    _check_resume_meta(ckpt["meta"], {"mode": mode, "task": task}, _RESUME_KEYS)
    if int(ckpt["epoch"]) > epochs:
        raise ResumeError(f"last.pth is at epoch {ckpt['epoch']} but train.epochs is {epochs}")
    best = run_dir / "best_model.pth"
    if not (best.is_file() or staged_path(best, f"epoch{int(ckpt['epoch'])}").is_file()):
        raise ResumeError(f"no best_model.pth in {run_dir}: cannot resume")
    return ckpt


def _settle_resume_dir(run_dir: Path, ckpt: dict) -> None:
    """Filesystem fix-ups for a resume, run only after every validation passed: finish an interrupted
    best-weights commit, then drop stale ``*.tmp`` files (partial writes of the crashed process)."""
    best = run_dir / "best_model.pth"
    recover_best(best, ckpt)
    for tmp in run_dir.glob("*.tmp"):
        tmp.unlink()
    if not best.is_file():
        raise ResumeError(f"no best_model.pth in {run_dir}: cannot resume")


def _drop_last_checkpoint(run_dir: Path, tcfg: dict) -> None:
    """After a successful run: remove last.pth (about 1 GB for vit-google) unless ``keep_last_checkpoint``."""
    if not tcfg.get("keep_last_checkpoint", False):
        (run_dir / "last.pth").unlink(missing_ok=True)


def run_vit(cfg: dict, mode: str, out_dir="runs", tracker: Tracker | None = None, resume_dir=None):
    """Full pipeline for a resolved config; writes and returns the run directory.

    ``resume_dir``: continue a crashed run in that directory from its ``last.pth``. ``cfg`` must then be the
    run's own ``config.resolved.yaml``; the run directory is reused and ``history.csv`` is cut back to the
    checkpoint epoch. A new tracker run (same name) is opened.
    """
    import matplotlib

    matplotlib.use("Agg")
    import torch

    cfg = copy.deepcopy(cfg)
    seed = int(cfg["seed"])
    set_seed(seed, bool(cfg.get("deterministic", False)))
    task = cfg["task"]
    tcfg = cfg["train"]
    device = resolve_device(cfg.get("device", "auto"))  # first: a bad device fails before any file is touched
    precision = resolve_precision(tcfg.get("precision", "auto"), device)
    log.info("precision %s", precision)
    early_stopping_patience(tcfg)  # validate now, not after data loading
    ckpt = _load_resume(resume_dir, mode, task, int(tcfg["epochs"])) if resume_dir else None
    data = prepare_data(cfg)
    meta = {
        "mode": mode,
        "task": task,
        "n_train": int(len(data.train_idx)),
        "n_val": int(len(data.val_idx)),
        "n_test": int(len(data.test_idx)),
        "n_classes": int(data.n_classes),
        "split_sha256": data.split_sha256,
        "split_forced_reason": data.forced_reason,
        "precision": precision,
        "model_revision": model_revision(mode, data.model_cfg),
    }
    if ckpt is not None:
        _check_resume_meta(ckpt["meta"], meta, _RESUME_DATA_KEYS)
        _check_resume_precision(ckpt["meta"], precision)
        _check_resume_revision(ckpt["meta"], meta["model_revision"])
        _settle_resume_dir(Path(resume_dir), ckpt)
        meta["split_forced_reason"] = ckpt["meta"].get("split_forced_reason")  # the stored config is already forced

    model = build_vit(mode, data.n_classes, data.model_cfg)
    preprocess = make_preprocessor(mode, data.model_cfg)

    method = f"vit-{mode}"
    tracker = tracker or Tracker(cfg, experiment=task)  # before the run dir: a bad tracking.uri leaves nothing behind
    if resume_dir:
        run_dir = Path(resume_dir)
    else:
        run_dir = unique_run_dir(out_dir, task, method, seed)
        with open(run_dir / "config.resolved.yaml", "w", encoding="utf8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    tracker.start(run_name=run_dir.name, params=cfg)
    try:
        best_path = run_dir / "best_model.pth"
        ctx = FitContext(tracker, run_dir / "last.pth", run_dir / "history.csv", ckpt, meta, precision)
        history, best_epoch = fit(model, data.train_loader, data.val_loader, tcfg, device, preprocess, best_path, ctx)

        # Single test evaluation, after training, with the validation-selected checkpoint.
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        y_true, y_pred = predict(model, data.test_loader, device, preprocess, precision)
        res = report_eval(
            y_true, y_pred, labels=np.arange(data.n_classes), names=data.classes, title=f"Test set (ViT {mode}, {task})"
        )

        metrics = {
            "scheduler": (
                scheduler_plan(tcfg["scheduler"], int(tcfg["epochs"]), len(data.train_loader), float(tcfg["lr"]))[
                    "info"
                ]
                if tcfg.get("scheduler")
                else None
            ),
            "task": task,
            "method": method,
            "split": cfg["split"],
            "split_forced_reason": meta["split_forced_reason"],
            **split_report(data.labels, data.train_idx, data.val_idx, data.test_idx, data.split_info),
            "vit_input": data.vit_input,
            "seed": seed,
            "device": device.type,
            **device_info(device),
            "precision": precision,
            "model_revision": meta["model_revision"],
            "batch_size": int(tcfg["batch_size"]),
            "n_train": meta["n_train"],
            "n_val": meta["n_val"],
            "n_test": meta["n_test"],
            "n_classes": meta["n_classes"],
            "epochs": len(history),
            "best_epoch": best_epoch,
            "stopped_early": len(history) < int(tcfg["epochs"]),
            "stop_epoch": len(history) if len(history) < int(tcfg["epochs"]) else None,
            "resumed_from_epoch": int(ckpt["epoch"]) if ckpt is not None else None,
            "best_val_accuracy": history[best_epoch - 1]["val_acc"],
            "test_accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "chance_uniform": res["chance_uniform"],
            "chance_majority": res["chance_majority"],
        }
        write_outputs(run_dir, metrics, res, data.classes, tracker)
        _drop_last_checkpoint(run_dir, tcfg)
    finally:
        tracker.end()
    log.info("test accuracy %.4f, wrote %s", res["accuracy"], run_dir)
    return run_dir
