"""Result files of a ``train_vit`` run (metrics.json, confusion.png, per_class.csv) and tracker logging."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np


def write_outputs(run_dir, metrics: dict, res: dict, classes, tracker) -> None:
    """Write confusion.png, per_class.csv and, LAST, metrics.json; then log metrics and artifacts.

    ``metrics.json`` is the run-finished marker (``train_vit._load_resume`` refuses a directory that has it),
    so it is written atomically after every other output: a crash in here leaves the run resumable.
    """
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    res["fig"].savefig(run_dir / "confusion.png", dpi=120)
    plt.close(res["fig"])
    with open(run_dir / "per_class.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["label", "support", "accuracy"])
        for lab, sup, acc in zip(classes, res["support"], res["per_class_accuracy"]):
            w.writerow([int(lab), int(sup), "" if np.isnan(acc) else float(acc)])
    tmp = run_dir / "metrics.json.tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(metrics, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, run_dir / "metrics.json")
    tracker.log_metrics({"test_accuracy": res["accuracy"], "best_val_accuracy": metrics["best_val_accuracy"]})
    for name in ("config.resolved.yaml", "metrics.json", "history.csv", "per_class.csv", "confusion.png"):
        tracker.log_artifact(run_dir / name)
