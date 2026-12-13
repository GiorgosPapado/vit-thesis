"""ViT model construction, preprocessing and device selection for ``train_vit`` (needs torch + transformers).

Nothing here loads a model or touches CUDA at import time.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger("emg_gesture")

MODES = ("google", "scratch")
GOOGLE_NAME = "google/vit-base-patch16-224-in21k"


def uses_pretrained(mode: str, model_cfg: dict | None) -> bool:
    """True when the run downloads/loads pretrained Hugging Face files (google mode, ``pretrained`` not false)."""
    return mode == "google" and bool((model_cfg or {}).get("pretrained", True))


def model_revision(mode: str, model_cfg: dict | None):
    """The pinned Hugging Face revision of a pretrained run, else ``None`` (scratch, or ``pretrained: false``)."""
    return _require_revision(model_cfg or {}) if uses_pretrained(mode, model_cfg) else None


def _require_revision(model_cfg: dict) -> str:
    revision = model_cfg.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            "model.pretrained=true needs model.revision to be a full 40-character lowercase hex Hugging Face "
            f"commit sha (a branch or tag name such as 'main' is not a pin; got {revision!r}): set it in the "
            "config, or set model.pretrained=false for a random init"
        )
    return revision


def build_vit(mode: str, n_classes: int, model_cfg: dict | None = None):
    """Return a ``ViTForImageClassification``.

    google: ``from_pretrained(model_cfg['name'], revision=model_cfg['revision'], num_labels=n_classes)`` (needs
    network or the Hugging Face cache; the revision is required); with ``pretrained: false`` a randomly
    initialised model from the remaining keys is built instead (smoke tests).
    scratch: ``ViTForImageClassification(ViTConfig(**model_cfg, num_labels=n_classes))``.
    """
    from transformers import ViTConfig, ViTForImageClassification

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    model_cfg = dict(model_cfg or {})
    name = model_cfg.pop("name", GOOGLE_NAME)
    pretrained = model_cfg.pop("pretrained", mode == "google")
    revision = model_cfg.pop("revision", None)
    if mode == "google" and pretrained:
        if int(model_cfg.get("image_size", 224)) != 224:
            raise ValueError("pretrained google ViT requires model.image_size=224")
        rev = _require_revision({"revision": revision})
        return ViTForImageClassification.from_pretrained(name, revision=rev, num_labels=n_classes)
    return ViTForImageClassification(ViTConfig(num_labels=n_classes, **model_cfg))


def make_preprocessor(mode: str, model_cfg: dict | None = None):
    """Batch preprocessing. google: what the notebook's ViTFeatureExtractor(do_rescale=False) did, i.e.
    bilinear resize to the processor size (a no-op at 224) then (x - image_mean) / image_std, with mean/std
    read from the pretrained preprocessor config at ``model.revision`` (0.5 for non-pretrained smoke runs).
    Implemented in torch so it does not depend on the image-processor backend (PIL backends reject values
    outside [0, 1]). scratch: identity (inputs are already z-scored)."""
    if mode != "google":
        return lambda x: x
    import torch
    import torch.nn.functional as F

    model_cfg = model_cfg or {}
    size = int(model_cfg.get("image_size", 224))
    mean, std = [0.5] * 3, [0.5] * 3
    if model_cfg.get("pretrained", True):
        from transformers import ViTImageProcessor

        revision = _require_revision(model_cfg)
        proc = ViTImageProcessor.from_pretrained(model_cfg.get("name", GOOGLE_NAME), revision=revision)
        mean, std = proc.image_mean, proc.image_std
        sz = proc.size
        size = int(sz["height"] if isinstance(sz, dict) else getattr(sz, "height", size))

    def preprocess(x):
        if x.shape[-2:] != (size, size):
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        m = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        sd = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        return (x - m) / sd

    return preprocess


def resolve_device(name="auto"):
    """Resolve the ``device`` setting (auto | cpu | cuda | cuda:N) to one pinned ``torch.device``.

    ``cuda`` means ``cuda:0``; ``auto`` is ``cuda:0`` when CUDA is available, else the CPU. An explicitly
    requested CUDA device that does not exist raises ``RuntimeError`` (never a silent fall back to the CPU).
    Logs the choice once.
    """
    import torch

    name = "auto" if name is None else str(name)
    if name not in ("auto", "cpu") and not re.fullmatch(r"cuda(:\d+)?", name):
        raise ValueError(f"device must be auto, cpu, cuda or cuda:N (e.g. cuda:1), got {name!r}")
    if name == "cpu":
        device = torch.device("cpu")
    elif name == "auto":
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"device={name} was requested but CUDA is not available (no CUDA build of torch, no "
                "driver or no GPU): set device=cpu (or auto) or install a CUDA-enabled torch"
            )
        index = int(name.partition(":")[2] or 0)
        count = torch.cuda.device_count()
        if index >= count:
            raise RuntimeError(
                f"device={name} was requested but only {count} CUDA device(s) are available "
                f"(cuda:0..cuda:{count - 1}): set device to one of them, or cpu"
            )
        device = torch.device("cuda", index)
    log.info("device %s (requested %s)", device, name)
    return device


def device_info(device) -> dict:
    """Run-provenance fields for metrics.json: device name and torch / CUDA versions."""
    import torch

    cuda = device.type == "cuda"
    return {
        "device_name": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda if cuda else None,
    }
