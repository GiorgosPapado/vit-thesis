"""Inspect the channels of raw GRABMyo WFDB records to decide which ones to drop before conversion.

Reads up to ``--n-records`` records (evenly spaced over the sorted list, so different sessions and
participants are covered), pools every sample per channel and prints ONE JSON document on stdout (no file
is written): for each channel its index, ``sig_name`` and standard deviation (physical units), and whether
it has near-zero variance (std below ``--rel-threshold`` times the median channel std, or exactly 0).
Use it with ``scripts/convert_dat_to_mat.py --channels`` (see the training handover).

    python scripts/inspect_channels.py --source-dir RAW --n-records 20

Requires ``wfdb`` (``pip install -e ".[convert]"``), imported lazily. Records without a ``.hea`` header or
with a different channel count than the first record are an error. NOT verified on real GRABMyo files (only
on synthetic records written with ``wfdb.wrsamp``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _import_wfdb():
    try:
        import wfdb
    except ImportError as e:
        raise SystemExit(
            "error: the 'wfdb' package is required; install it with `pip install wfdb` or "
            '`pip install -e ".[convert]"`'
        ) from e
    return wfdb


def find_records(source: Path) -> list[Path]:
    """Record paths (header path without suffix) that have both ``.hea`` and ``.dat``, sorted."""
    return [hea.with_suffix("") for hea in sorted(source.rglob("*.hea")) if hea.with_suffix(".dat").is_file()]


def pick_records(records: list[Path], n: int) -> list[Path]:
    """``n`` records evenly spaced over ``records`` (all of them when there are at most ``n``)."""
    if n < 1:
        raise ValueError(f"--n-records must be >= 1, got {n}")
    if len(records) <= n:
        return list(records)
    return [records[(k * len(records)) // n] for k in range(n)]


def summarise(signals: list, names: list[str], rel_threshold: float) -> list[dict]:
    """Per-channel index, name, std (pooled over all samples of ``signals``, a list of (time, channels)
    arrays) and the near-zero-variance flag."""
    import numpy as np

    pooled = np.concatenate([np.asarray(s, dtype=np.float64) for s in signals], axis=0)
    std = np.nan_to_num(pooled.std(axis=0), nan=0.0)
    cutoff = rel_threshold * float(np.median(std))
    return [
        {
            "index": i,
            "sig_name": names[i],
            "std": float(std[i]),
            "near_zero_variance": bool(std[i] == 0.0 or std[i] < cutoff),
        }
        for i in range(len(names))
    ]


def inspect(source: Path, n_records: int, rel_threshold: float) -> dict:
    """Read the records and return the JSON-ready report."""
    wfdb = _import_wfdb()
    found = find_records(source)
    if not found:
        raise ValueError(f"no .hea/.dat records under {source}")
    chosen = pick_records(found, n_records)
    signals, names = [], None
    for rec in chosen:
        r = wfdb.rdrecord(str(rec))
        if r.p_signal is None:
            raise ValueError(f"record {rec} has no physical signal")
        if names is None:
            names = list(r.sig_name)
        elif list(r.sig_name) != names:
            raise ValueError(f"record {rec} has channels {list(r.sig_name)}, expected {names}")
        signals.append(r.p_signal)
    channels = summarise(signals, names or [], rel_threshold)
    return {
        "source_records_found": len(found),
        "n_records_read": len(chosen),
        "n_channels": len(channels),
        "rel_threshold": rel_threshold,
        "channels": channels,
        "near_zero_variance_indices": [c["index"] for c in channels if c["near_zero_variance"]],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print per-channel std of raw WFDB records as JSON (stdout only).")
    ap.add_argument("--source-dir", type=Path, required=True, help="root of the raw dataset copy")
    ap.add_argument("--n-records", type=int, default=20, help="number of records to read (default 20)")
    ap.add_argument(
        "--rel-threshold",
        type=float,
        default=0.01,
        help="flag a channel whose std is below this fraction of the median std (default 0.01)",
    )
    args = ap.parse_args(argv)
    if not args.source_dir.is_dir():
        ap.error(f"--source-dir {args.source_dir} is not a directory")
    try:
        report = inspect(args.source_dir, args.n_records, args.rel_threshold)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
