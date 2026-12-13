import csv
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("transformers")

from emg_gesture import train_vit, vit_data  # noqa: E402
from emg_gesture.cli import TASKS, main  # noqa: E402
from emg_gesture.runs import load_config  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY_MODEL = {
    "image_size": 32,
    "patch_size": 8,
    "hidden_size": 16,
    "num_attention_heads": 2,
    "num_hidden_layers": 1,
    "intermediate_size": 32,
}
TINY = [f"model.{k}={v}" for k, v in TINY_MODEL.items()] + [
    "model.pretrained=false",
    "train.epochs=3",
    "train.batch_size=4",
    "device=cpu",
    "target_length=40",
    "expected_channels=4",
]


def _run(mode, task, mat_dir, out, *extra):
    argv = [
        f"vit-{mode}",
        "--task",
        task,
        "--config-dir",
        str(CONFIGS),
        "--out-dir",
        str(out),
        "--set",
        f"data_dir={mat_dir}",
    ]
    for item in (*TINY, *extra):
        argv += ["--set", item]
    assert main(argv) == 0
    (run,) = [p for p in Path(out).iterdir() if p.name.startswith(f"{task}_vit-{mode}_")]
    return run


def test_config_merge_all_tasks():
    for mode, ep, bs in (("google", 50, 32), ("scratch", 500, 256)):
        for task in TASKS:
            cfg = load_config(CONFIGS, f"vit_{mode}", task)
            assert cfg["train"]["epochs"] == ep and cfg["train"]["batch_size"] == bs
            assert cfg["test_size"] == 0.2 and cfg["val_size"] == 0.2 and cfg["train"]["lr"] == 1e-4


@pytest.mark.parametrize("mode", ["google", "scratch"])
def test_smoke_both_modes(mode, mat_dir, tmp_path):
    run = _run(mode, "10gest", mat_dir, tmp_path / "runs", "seed=3")
    for name in (
        "config.resolved.yaml",
        "metrics.json",
        "confusion.png",
        "per_class.csv",
        "history.csv",
        "best_model.pth",
    ):
        assert (run / name).stat().st_size > 0
    with open(run / "history.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 and float(rows[0]["val_loss"]) > 0
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["epochs"] == 3 and 0 <= metrics["test_accuracy"] <= 1
    val = [float(r["val_acc"]) for r in rows]
    assert 1 <= metrics["best_epoch"] <= 3 and rows[metrics["best_epoch"] - 1]["val_acc"] == str(max(val))
    assert metrics["macro_f1"] is not None and metrics["split_mode"] == "grouped"
    assert set(metrics["class_counts"]) == {"train", "val", "test"}
    assert metrics["split"] == "grouped"
    assert yaml.safe_load((run / "config.resolved.yaml").read_text())["seed"] == 3


def test_participant_task_forces_random(mat_dir, tmp_path):
    run = _run("scratch", "5part", mat_dir, tmp_path / "runs", "train.epochs=1")
    assert json.loads((run / "metrics.json").read_text())["split"] == "random"


def test_test_eval_once_after_training_with_val_selected_checkpoint(mat_dir, tmp_path, monkeypatch):
    events = []
    real_fit, real_report, real_predict = train_vit.fit, train_vit.report_eval, train_vit.predict

    def fit(*a, **k):
        out = real_fit(*a, **k)
        events.append(("fit_done", out))
        return out

    def predict(model, loader, *a, **k):
        events.append(("predict", len(loader.dataset)))
        return real_predict(model, loader, *a, **k)

    def report(*a, **k):
        events.append(("report",))
        return real_report(*a, **k)

    monkeypatch.setattr(train_vit, "fit", fit)
    monkeypatch.setattr(train_vit, "predict", predict)
    monkeypatch.setattr(train_vit, "report_eval", report)
    run = _run("scratch", "10gest", mat_dir, tmp_path / "runs")
    assert [e[0] for e in events] == ["fit_done", "predict", "report"]  # one test pass, after training
    metrics = json.loads((run / "metrics.json").read_text())
    assert events[1][1] == metrics["n_test"]
    history, best_epoch = events[0][1]
    assert (
        best_epoch == max(range(len(history)), key=lambda i: (history[i]["val_acc"], -history[i]["val_loss"], -i)) + 1
    )
    assert metrics["best_val_accuracy"] == history[best_epoch - 1]["val_acc"]


def test_fit_tracks_best_validation_epoch():
    import torch

    model = train_vit.build_vit("scratch", 3, TINY_MODEL)
    x = torch.randn(8, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    loader = [(x[:4], y[:4]), (x[4:], y[4:])]
    with tempfile.TemporaryDirectory() as d:
        hist, best = train_vit.fit(
            model, loader, loader, {"epochs": 2, "lr": 1e-3}, torch.device("cpu"), lambda t: t, Path(d) / "b.pth"
        )
        assert (Path(d) / "b.pth").exists()
    assert len(hist) == 2 and best in (1, 2)


def test_warmup_cosine_matches_notebook_formula():
    f = train_vit.warmup_cosine_lambda(5, 500)
    assert f(0) == pytest.approx(0.2) and f(4) == pytest.approx(1.0)
    assert f(5) == pytest.approx(1.0) and f(255) == pytest.approx(0.5 * (1 + np.cos(250 * np.pi / 495)))


def test_build_vit_rejects_bad_mode():
    with pytest.raises(ValueError):
        train_vit.build_vit("nope", 3)


def test_warmup_cosine_clamped_past_max_steps():
    f = train_vit.warmup_cosine_lambda(5, 500)
    assert f(499) > 0.0 and f(500) == 0.0 and f(5000) == 0.0  # floor after the schedule ends
    g = train_vit.warmup_cosine_lambda(5, 500, eta_min=1e-6, base_lr=1e-4)
    assert g(500) == pytest.approx(0.01) and g(10**6) == pytest.approx(0.01)
    assert g(255) == pytest.approx(0.01 + 0.99 * 0.5 * (1 + np.cos(250 * np.pi / 495)))  # inside: unchanged


def test_warmup_cosine_warmup_not_below_max_no_zero_division():
    for warmup, mx in ((10, 10), (20, 10), (0, 10)):
        f = train_vit.warmup_cosine_lambda(warmup, mx)
        vals = [f(s) for s in range(0, 30)]
        assert all(0.0 <= v <= 1.0 for v in vals) and vals[-1] == 0.0


def test_is_better_tie_breaks_on_lower_val_loss():
    assert train_vit.is_better(0.5, 1.0, 0.4, 0.1)
    assert not train_vit.is_better(0.4, 0.1, 0.5, 1.0)
    assert train_vit.is_better(0.5, 0.8, 0.5, 0.9)  # tie on accuracy, lower loss wins
    assert not train_vit.is_better(0.5, 0.9, 0.5, 0.8)
    assert not train_vit.is_better(0.5, 0.9, 0.5, 0.9)  # full tie keeps the earlier epoch


def test_fit_keeps_lower_loss_epoch_on_accuracy_tie(monkeypatch):
    import torch

    model = train_vit.build_vit("scratch", 3, TINY_MODEL)
    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 0])
    saved = []
    monkeypatch.setattr(torch, "save", lambda sd, path: saved.append(path))
    losses = iter([2.0, 1.0, 1.5])
    monkeypatch.setattr(
        train_vit, "_batch_stats", lambda logits, t, loss: (next(losses) if not loss.requires_grad else 0.0, 2, 4)
    )
    with tempfile.TemporaryDirectory() as d:
        _, best = train_vit.fit(
            model, [(x, y)], [(x, y)], {"epochs": 3, "lr": 1e-3}, torch.device("cpu"), lambda t: t, Path(d) / "b.pth"
        )
    assert best == 2  # equal val accuracy every epoch; epoch 2 has the lowest val loss


def test_run_vit_channel_stats_uses_train_files_only_and_split_is_participant_disjoint(mat_dir, tmp_path, monkeypatch):
    from emg_gesture.data import extract_group_from_filename

    seen = {}
    real_stats, real_split = vit_data.channel_stats, vit_data.split_files_info

    def stats(files, *a, **k):
        seen["stats"] = list(files)
        return real_stats(files, *a, **k)

    def split(files, *a, **k):
        out = real_split(files, *a, **k)
        seen["files"], seen["idx"] = list(files), out[:3]
        return out

    monkeypatch.setattr(vit_data, "channel_stats", stats)
    monkeypatch.setattr(vit_data, "split_files_info", split)
    _run("scratch", "10gest", mat_dir, tmp_path / "runs", "train.epochs=1")
    tr, va, te = ([seen["files"][i] for i in idx] for idx in seen["idx"])
    assert seen["stats"] == tr
    assert not set(seen["stats"]) & (set(va) | set(te))
    groups = [{extract_group_from_filename(p) for p in part} for part in (tr, va, te)]
    assert all(groups)
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])


def test_vit_scratch_seeds_aggregate(mat_dir, tmp_path):
    out = tmp_path / "runs"
    argv = [
        "vit-scratch",
        "--task",
        "10gest",
        "--config-dir",
        str(CONFIGS),
        "--out-dir",
        str(out),
        "--seeds",
        "1,2",
        "--set",
        f"data_dir={mat_dir}",
    ]
    for item in (*TINY, "train.epochs=1"):
        argv += ["--set", item]
    assert main(argv) == 0
    (agg,) = [p for p in out.iterdir() if "aggregate" in p.name]
    data = json.loads((agg / "aggregate.json").read_text())
    assert data["seeds"] == [1, 2] and len(data["per_seed"]) == 2 and "macro_f1" in data


def _lrs(scfg, epochs, spe, lr=1.0):
    plan = train_vit.scheduler_plan(scfg, epochs, spe, lr)
    return [plan["fn"](i) * lr for i in range(plan["info"]["total_steps"])], plan["info"]


def test_scheduler_default_uses_real_optimiser_steps():
    scfg = {"name": "warmup_cosine", "warmup_epochs": 5, "max_epochs": 500, "eta_min": 0.0}
    lrs, info = _lrs(scfg, 50, 20)
    assert info["mode"] == "optimiser_steps" and info["total_steps"] == 1000 and info["warmup_steps"] == 100
    assert lrs[99] == pytest.approx(1.0)  # peak at the end of warmup
    assert lrs[100] == pytest.approx(1.0)
    after = lrs[100:]
    assert all(a >= b - 1e-12 for a, b in zip(after, after[1:]))
    assert lrs[-1] < 1e-3  # approaches the floor (0) at the last step
    assert sum(v > 0 for v in lrs) >= 0.9 * len(lrs)
    plan = train_vit.scheduler_plan(scfg, 50, 20, 1.0)
    assert plan["fn"](1000) == 0.0  # exactly the floor only after the final step


def test_scheduler_default_floor_ratio():
    scfg = {"name": "warmup_cosine", "warmup_epochs": 1, "max_epochs": 9, "eta_min_ratio": 0.1}
    lrs, _ = _lrs(scfg, 10, 5)
    assert min(lrs) >= 0.1 - 1e-12 and lrs[-1] == pytest.approx(0.1, abs=1e-2)


def test_scheduler_legacy_matches_previous_behaviour():
    scfg = {"name": "warmup_cosine", "legacy_epoch_units": True, "warmup_epochs": 5, "max_epochs": 500}
    plan = train_vit.scheduler_plan(scfg, 3, 1000, 1e-4)
    ref = train_vit.warmup_cosine_lambda(5, 500, 0.0, 1e-4)
    assert plan["info"]["mode"] == "legacy_epoch_units" and plan["info"]["total_steps"] == 500
    assert all(plan["fn"](i) == ref(i) for i in (0, 4, 5, 255, 499, 500, 5000))
    assert plan["fn"](500) == 0.0
    guard = train_vit.scheduler_plan({**scfg, "warmup_epochs": 20, "max_epochs": 10}, 3, 100, 1.0)["fn"]
    assert all(0.0 <= guard(i) <= 1.0 for i in range(30))


def test_metrics_record_scheduler_mode(mat_dir, tmp_path):
    run = _run(
        "scratch", "10gest", mat_dir, tmp_path / "runs", "train.epochs=2", "train.scheduler.legacy_epoch_units=true"
    )
    m = json.loads((run / "metrics.json").read_text())
    assert m["scheduler"]["mode"] == "legacy_epoch_units"
    run = _run("scratch", "10gest", mat_dir, tmp_path / "runs2", "train.epochs=2")
    m = json.loads((run / "metrics.json").read_text())
    assert m["scheduler"]["mode"] == "optimiser_steps" and m["scheduler"]["total_steps"] % 2 == 0


def test_bad_tracking_uri_leaves_no_run_dir(mat_dir, tmp_path, monkeypatch):
    import sys
    import types

    fake = types.ModuleType("mlflow")
    fake.set_tracking_uri = fake.set_experiment = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    cfg = load_config(
        CONFIGS,
        "vit_scratch",
        "10gest",
        [f"data_dir={mat_dir}", *TINY, "tracking.enabled=true", "tracking.uri=/abs/path"],
    )
    out = tmp_path / "runs"
    with pytest.raises(ValueError, match="absolute"):
        train_vit.run_vit(cfg, "scratch", out)
    assert not out.exists() or not any(out.iterdir())


# --- 4. resume and per-epoch history (docs/plans/pre-training-fixes.md item 4) ---
# Exact equality of a resumed run holds on CPU with num_workers=0 (the TINY overrides); on GPU or with workers
# a resumed run is only statistically equivalent.
# seed 5: the validation-selected best epoch is 2 of 3 (epoch 1 is best first, then epoch 2 replaces it), so a
# crash in epoch 3 must restore best_val/best_loss/best_epoch and best_model.pth from the checkpoint
AUG = ("augment.enabled=true", "seed=5")
COST_COLUMNS = ("epoch_time_s", "peak_mem_mb", "peak_reserved_mb")
RESUME = ["vit-scratch", "--task", "10gest", "--resume"]


def _argv(mode, task, mat_dir, out, *extra):
    argv = [
        "vit-" + mode,
        "--task",
        task,
        "--config-dir",
        str(CONFIGS),
        "--out-dir",
        str(out),
        "--set",
        f"data_dir={mat_dir}",
    ]
    for item in (*TINY, *extra):
        argv += ["--set", item]
    return argv


def _only_run(out):
    (run,) = [p for p in Path(out).iterdir() if p.is_dir()]
    return run


def _history(run):
    with open(run / "history.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def _metrics(run):
    return json.loads((run / "metrics.json").read_text())


def _crash_on_call(m, name, n):
    """Within ``m`` (a monkeypatch context), make ``train_vit.<name>`` raise on its n-th call (1-based)."""
    real, calls = getattr(train_vit, name), []

    def wrapper(*a, **k):
        calls.append(1)
        if len(calls) == n:
            raise RuntimeError("simulated crash")
        return real(*a, **k)

    m.setattr(train_vit, name, wrapper)


def _same_history(a, b):
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        assert ra.keys() == rb.keys()
        for k in ra:
            if k in COST_COLUMNS:  # wall time and memory differ between runs
                continue
            assert float(ra[k]) == pytest.approx(float(rb[k]), rel=1e-6, abs=1e-8), (ra["epoch"], k)


def _crash_run(mat_dir, out, monkeypatch, name, n, *extra):
    with monkeypatch.context() as m:
        _crash_on_call(m, name, n)
        with pytest.raises(RuntimeError, match="simulated crash"):
            main(_argv("scratch", "10gest", mat_dir, out, *AUG, *extra))
    return _only_run(out)


def test_resume_after_crash_equals_uninterrupted_run(mat_dir, tmp_path, monkeypatch):
    import torch

    crash_epoch = 3
    full = _run("scratch", "10gest", mat_dir, tmp_path / "full", *AUG)
    ref = _metrics(full)
    assert ref["best_epoch"] < crash_epoch  # the best state must come from last.pth, not be rediscovered
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", crash_epoch)
    assert len(_history(run)) == 2 and (run / "last.pth").exists() and not (run / "metrics.json").exists()
    saved = torch.load(run / "last.pth", weights_only=True)
    restored, real_restore = [], train_vit._restore
    monkeypatch.setattr(train_vit, "_restore", lambda *a, **k: restored.append(real_restore(*a, **k)) or restored[-1])
    assert main([*RESUME, str(run)]) == 0
    (prog,) = restored  # best_val / best_loss / best_epoch come back exactly as checkpointed
    assert (prog.best_val, prog.best_loss, prog.best_epoch) == (
        saved["best_val"],
        saved["best_loss"],
        saved["best_epoch"],
    )
    assert prog.best_epoch == ref["best_epoch"] and 0 < prog.best_val and prog.best_loss < math.inf
    _same_history(_history(run), _history(full))
    got = _metrics(run)
    assert got["best_epoch"] == ref["best_epoch"] and got["test_accuracy"] == ref["test_accuracy"]
    assert got["resumed_from_epoch"] == 2 and ref["resumed_from_epoch"] is None
    sd_got = torch.load(run / "best_model.pth", weights_only=True)
    sd_ref = torch.load(full / "best_model.pth", weights_only=True)
    assert all(torch.allclose(sd_got[k], sd_ref[k], atol=1e-6) for k in sd_ref)
    assert not (run / "last.pth").exists() and not list(run.glob("*.tmp"))


def test_resume_needs_the_rng_state_to_match(mat_dir, tmp_path, monkeypatch):
    """Control for the test above: with the RNG restore disabled the resumed run diverges."""
    full = _run("scratch", "10gest", mat_dir, tmp_path / "full", *AUG)
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 3)
    monkeypatch.setattr(train_vit, "restore_rng", lambda *a, **k: None)
    assert main([*RESUME, str(run)]) == 0
    assert [r["train_loss"] for r in _history(run)] != [r["train_loss"] for r in _history(full)]


def test_resume_after_crash_between_history_row_and_checkpoint(mat_dir, tmp_path, monkeypatch):
    import torch

    full = _run("scratch", "10gest", mat_dir, tmp_path / "full", *AUG)
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "save_last", 2)  # epoch 2 row written, last.pth not
    assert len(_history(run)) == 2
    assert torch.load(run / "last.pth", weights_only=True)["epoch"] == 1
    assert main([*RESUME, str(run)]) == 0
    _same_history(_history(run), _history(full))  # the unchecked epoch-2 row was cut and recomputed
    assert _metrics(run)["resumed_from_epoch"] == 1 and not list(run.glob("*.tmp*"))


def test_crash_after_last_epoch_resumes_straight_to_evaluation(mat_dir, tmp_path, monkeypatch):
    full = _run("scratch", "10gest", mat_dir, tmp_path / "full", *AUG)
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "predict", 1)  # all 3 epochs done, test eval dies
    assert len(_history(run)) == 3 and not (run / "metrics.json").exists()
    trained = []
    real = train_vit._train_one_epoch
    monkeypatch.setattr(train_vit, "_train_one_epoch", lambda *a, **k: trained.append(1) or real(*a, **k))
    assert main([*RESUME, str(run)]) == 0
    assert trained == []  # no training epoch ran
    got = _metrics(run)
    assert got["epochs"] == 3 and got["resumed_from_epoch"] == 3
    assert got["test_accuracy"] == _metrics(full)["test_accuracy"]


def test_history_row_is_on_disk_before_the_next_epoch_starts(mat_dir, tmp_path, monkeypatch):
    out, seen, real = tmp_path / "runs", [], train_vit._train_one_epoch

    def spy(*a, **k):
        run = _only_run(out)
        seen.append(len(_history(run)) if (run / "history.csv").exists() else 0)
        return real(*a, **k)

    monkeypatch.setattr(train_vit, "_train_one_epoch", spy)
    assert main(_argv("scratch", "10gest", mat_dir, out)) == 0
    assert seen == [0, 1, 2]


def test_last_checkpoint_removed_on_success_unless_kept(mat_dir, tmp_path):
    import torch

    run = _run("scratch", "10gest", mat_dir, tmp_path / "a", "train.epochs=2")
    assert not (run / "last.pth").exists() and not list(run.glob("*.tmp*"))
    kept = _run("scratch", "10gest", mat_dir, tmp_path / "b", "train.epochs=2", "train.keep_last_checkpoint=true")
    ckpt = torch.load(kept / "last.pth", map_location="cpu", weights_only=True)  # no pickled objects needed
    assert ckpt["epoch"] == 2 and len(ckpt["history"]) == 2 and ckpt["scheduler"] is not None
    assert {"python", "numpy", "torch", "cuda", "generator"} == set(ckpt["rng"])
    assert ckpt["meta"]["task"] == "10gest" and ckpt["meta"]["mode"] == "scratch"
    assert len(ckpt["meta"]["split_sha256"]) == 64


def test_configs_do_not_keep_last_checkpoint_by_default():
    for mode in ("google", "scratch"):
        assert load_config(CONFIGS, f"vit_{mode}", "10gest")["train"]["keep_last_checkpoint"] is False


def test_resume_rejects_finished_run(mat_dir, tmp_path):
    run = _run("scratch", "10gest", mat_dir, tmp_path / "a", "train.epochs=1", "train.keep_last_checkpoint=true")
    with pytest.raises(SystemExit, match="metrics.json"):
        main([*RESUME, str(run)])


def test_resume_rejects_mode_and_data_mismatch(mat_dir, tmp_path, monkeypatch):
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 2)
    with pytest.raises(SystemExit, match="mode"):
        main(["vit-google", "--task", "10gest", "--resume", str(run)])
    cfg = yaml.safe_load((run / "config.resolved.yaml").read_text())
    cfg["test_size"] = 0.5
    with pytest.raises(train_vit.ResumeError, match="n_test"):
        train_vit.run_vit(cfg, "scratch", tmp_path / "x", resume_dir=run)


def test_resume_without_last_checkpoint_fails(tmp_path):
    cfg = {"task": "10gest", "seed": 1, "data_dir": str(tmp_path), "train": {"epochs": 1}}
    (tmp_path / "config.resolved.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match="last.pth"):
        main([*RESUME, str(tmp_path)])


def test_resume_corrupt_or_unknown_last_checkpoint_is_a_clean_exit(mat_dir, tmp_path, monkeypatch):
    import torch

    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 2)
    (run / "last.pth").write_bytes(b"not a checkpoint")
    with pytest.raises(SystemExit, match="last.pth is unreadable"):
        main([*RESUME, str(run)])
    torch.save({"version": 99}, run / "last.pth")
    with pytest.raises(SystemExit, match="not a usable"):
        main([*RESUME, str(run)])


def test_check_resume_meta_compares_the_split_fingerprint():
    keys = train_vit._RESUME_DATA_KEYS
    old = {"n_train": 8, "n_val": 4, "n_test": 4, "n_classes": 3, "split_sha256": "a" * 64}
    train_vit._check_resume_meta(old, dict(old), keys)
    with pytest.raises(train_vit.ResumeError, match="split_sha256"):
        train_vit._check_resume_meta(old, {**old, "split_sha256": "b" * 64}, keys)
    with pytest.raises(train_vit.ResumeError, match="split_sha256"):
        train_vit._check_resume_meta({k: v for k, v in old.items() if k != "split_sha256"}, old, keys)


def test_split_fingerprint_ignores_directories_and_tracks_order_and_membership():
    fp = vit_data.split_fingerprint
    assert fp(["/a/x.mat"], ["/a/y.mat"], ["/a/z.mat"]) == fp(["/b/x.mat"], ["/b/y.mat"], ["/b/z.mat"])
    base = fp(["x"], ["y"], ["z"])
    assert base != fp(["y"], ["x"], ["z"]) and base != fp(["x", "y"], [], ["z"]) and base != fp(["x"], ["y"], ["w"])
    assert fp(["x", "y"], ["z"], ["w"]) != fp(["y", "x"], ["z"], ["w"])


def test_resume_rejects_same_counts_but_different_split(mat_dir, tmp_path, monkeypatch):
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 2)
    monkeypatch.setattr(vit_data, "split_fingerprint", lambda *a: "0" * 64)
    with pytest.raises(SystemExit, match="split_sha256"):
        main([*RESUME, str(run)])
    assert (run / "last.pth").exists()


def test_resume_sweeps_stale_tmp_files(mat_dir, tmp_path, monkeypatch):
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 2)
    for name in ("last.pth.tmp", "history.csv.tmp", "best_model.pth.epoch9.tmp", "metrics.json.tmp"):
        (run / name).write_bytes(b"partial")
    assert main([*RESUME, str(run)]) == 0
    assert not list(run.glob("*.tmp"))


def test_failed_resume_validation_leaves_the_run_directory_untouched(mat_dir, tmp_path, monkeypatch):
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 3)  # last.pth: epoch 2, best 2
    before = (run / "best_model.pth").read_bytes()
    stale, staged = run / "last.pth.tmp", run / "best_model.pth.epoch2.tmp"
    stale.write_bytes(b"x")
    staged.write_bytes(b"would replace best_model.pth if recovery ran")
    cfg = yaml.safe_load((run / "config.resolved.yaml").read_text())
    cfg["test_size"] = 0.5
    with pytest.raises(train_vit.ResumeError, match="n_test"):
        train_vit.run_vit(cfg, "scratch", tmp_path / "x", resume_dir=run)
    assert (run / "best_model.pth").read_bytes() == before and stale.exists() and staged.exists()


def test_crash_at_the_best_weights_commit_is_recovered_on_resume(mat_dir, tmp_path, monkeypatch):
    import torch

    full = _run("scratch", "10gest", mat_dir, tmp_path / "full", *AUG)
    assert _metrics(full)["best_epoch"] == 2  # epoch 1 was best first, so the commit replaces an older file
    out, real_replace = tmp_path / "crashed", os.replace

    def replace(src, dst, *a, **k):
        if Path(src).name == "best_model.pth.epoch2.tmp" and Path(dst).name == "best_model.pth":
            raise RuntimeError("simulated crash")
        return real_replace(src, dst, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", replace)
        with pytest.raises(RuntimeError, match="simulated crash"):
            main(_argv("scratch", "10gest", mat_dir, out, *AUG))
    run = _only_run(out)
    last = torch.load(run / "last.pth", weights_only=True)
    assert (last["epoch"], last["best_epoch"]) == (2, 2) and (run / "best_model.pth.epoch2.tmp").exists()
    epoch1 = torch.load(run / "best_model.pth", weights_only=True)  # the commit did not happen
    assert main([*RESUME, str(run)]) == 0
    got = torch.load(run / "best_model.pth", weights_only=True)
    want = torch.load(full / "best_model.pth", weights_only=True)
    assert all(torch.allclose(got[k], want[k], atol=1e-6) for k in want)
    assert any(not torch.equal(got[k], epoch1[k]) for k in want)  # really epoch 2, not the epoch-1 file
    assert _metrics(run)["best_epoch"] == 2 and not list(run.glob("*.tmp"))


def test_crash_while_writing_outputs_leaves_the_run_resumable(mat_dir, tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    def boom(*a, **k):
        raise RuntimeError("simulated crash")

    out = tmp_path / "crashed"
    with monkeypatch.context() as m:
        m.setattr(Figure, "savefig", boom)
        with pytest.raises(RuntimeError, match="simulated crash"):
            main(_argv("scratch", "10gest", mat_dir, out, *AUG))
    run = _only_run(out)
    assert not (run / "metrics.json").exists() and (run / "last.pth").exists()  # metrics.json is written last
    assert main([*RESUME, str(run)]) == 0
    assert _metrics(run)["resumed_from_epoch"] == 3 and (run / "confusion.png").stat().st_size > 0


# --- 5. bf16 autocast and measurement fields (docs/plans/pre-training-fixes.md item 5) ---
# The real bf16 path (CUDA) is NEEDS-HARDWARE; here the CPU fp32 path and the resolution logic are tested, and
# autocast is exercised on CPU at unit level only (the training path never selects bf16 on CPU).
def _cuda_like(monkeypatch, bf16):
    import types

    import torch

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16)
    return types.SimpleNamespace(type="cuda")


def test_resolve_precision_on_cpu():
    import torch

    cpu = torch.device("cpu")
    assert train_vit.resolve_precision("auto", cpu) == "fp32"
    assert train_vit.resolve_precision(None, cpu) == "fp32"
    assert train_vit.resolve_precision("fp32", cpu) == "fp32"
    with pytest.raises(ValueError, match="bf16.*CPU.*auto or fp32"):
        train_vit.resolve_precision("bf16", cpu)
    with pytest.raises(ValueError, match="one of"):
        train_vit.resolve_precision("fp16", cpu)


def test_resolve_precision_on_cuda_follows_bf16_support(monkeypatch):
    dev = _cuda_like(monkeypatch, True)
    assert train_vit.resolve_precision("auto", dev) == "bf16"
    assert train_vit.resolve_precision("bf16", dev) == "bf16"
    assert train_vit.resolve_precision("fp32", dev) == "fp32"
    dev = _cuda_like(monkeypatch, False)
    assert train_vit.resolve_precision("auto", dev) == "fp32"
    with pytest.raises(ValueError, match="no bf16 support"):
        train_vit.resolve_precision("bf16", dev)


def test_resolve_precision_counts_native_bf16_only(monkeypatch):
    import types

    import torch

    calls = []

    def fake(including_emulation=True):  # a pre-Ampere GPU: bf16 only through emulation
        calls.append(including_emulation)
        return including_emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fake)
    dev = types.SimpleNamespace(type="cuda")
    assert train_vit.resolve_precision("auto", dev) == "fp32"
    with pytest.raises(ValueError, match="no bf16 support"):
        train_vit.resolve_precision("bf16", dev)
    assert calls == [False, False]  # the kwarg is always passed


def test_resolve_precision_falls_back_to_compute_capability(monkeypatch):
    import types

    import torch

    def old_torch(*a, **k):
        if k:
            raise TypeError("is_bf16_supported() got an unexpected keyword argument")
        return True  # an old torch that counts emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", old_torch)
    dev = types.SimpleNamespace(type="cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (7, 5))
    assert train_vit.resolve_precision("auto", dev) == "fp32"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 0))
    assert train_vit.resolve_precision("auto", dev) == "bf16"


def _spy_autocast(monkeypatch):
    import torch

    seen, real = [], torch.autocast

    def spy(*a, **k):
        seen.append(k)
        return real(*a, **k)

    monkeypatch.setattr(torch, "autocast", spy)
    return seen


def _tiny_loader():
    import torch

    x = torch.randn(8, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    return [(x[:4], y[:4]), (x[4:], y[4:])]


@pytest.mark.parametrize("precision, enabled", [("bf16", True), ("fp32", False)])
def test_autocast_wraps_train_val_and_predict(monkeypatch, tmp_path, precision, enabled):
    import torch

    seen = _spy_autocast(monkeypatch)
    model, loader, cpu = train_vit.build_vit("scratch", 3, TINY_MODEL), _tiny_loader(), torch.device("cpu")
    ctx = train_vit.FitContext(precision=precision)
    train_vit.fit(model, loader, loader, {"epochs": 1, "lr": 1e-3}, cpu, lambda t: t, tmp_path / "b.pth", ctx)
    assert len(seen) == 4  # 2 train batches + 2 validation batches
    train_vit.predict(model, loader, cpu, lambda t: t, precision)
    assert len(seen) == 6  # + 2 predict batches
    assert all(k["enabled"] is enabled and k["device_type"] == "cpu" and k["dtype"] == torch.bfloat16 for k in seen)
    for p in model.parameters():  # autocast only: the master weights stay fp32
        assert p.dtype == torch.float32


@pytest.mark.parametrize("precision, enabled", [("bf16", True), ("fp32", False)])
def test_autocast_covers_forward_and_loss_but_not_backward_or_step(precision, enabled):
    import torch

    model, loader, cpu = train_vit.build_vit("scratch", 3, TINY_MODEL), _tiny_loader(), torch.device("cpu")
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    seen = {"forward": [], "loss": [], "step": []}
    criterion, real_step = torch.nn.CrossEntropyLoss(), optimizer.step

    def preprocess(x):
        seen["forward"].append(torch.is_autocast_enabled("cpu"))
        return x

    def loss_fn(logits, y):
        seen["loss"].append(torch.is_autocast_enabled("cpu"))
        return criterion(logits, y)

    def step():
        seen["step"].append(torch.is_autocast_enabled("cpu"))
        return real_step()

    optimizer.step = step
    tr = train_vit._Trainer(model, optimizer, None, loss_fn, cpu, preprocess, 1.0, precision)
    loss, acc = train_vit._train_one_epoch(tr, loader)  # CPU bf16 is only gated in resolve_precision
    assert math.isfinite(loss) and 0 <= acc <= 1
    assert seen["forward"] == seen["loss"] == [enabled] * 2
    assert seen["step"] == [False] * 2
    assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in model.parameters())


def test_history_has_cost_columns_and_metrics_record_precision(mat_dir, tmp_path):
    run = _run("scratch", "10gest", mat_dir, tmp_path / "runs")
    rows = _history(run)
    assert [*COST_COLUMNS] == list(rows[0])[-3:]
    assert all(
        float(r["epoch_time_s"]) > 0 and r["peak_mem_mb"] == "" and r["peak_reserved_mb"] == "" for r in rows
    )  # CPU: no memory figures
    m = _metrics(run)
    assert m["precision"] == "fp32" and m["batch_size"] == 4  # TINY: batch_size=4, device=cpu, auto -> fp32
    assert m["scheduler"]["steps_per_epoch"] > 0


def test_bf16_on_cpu_fails_before_any_run_directory_is_created(mat_dir, tmp_path):
    out = tmp_path / "runs"
    cfg = load_config(CONFIGS, "vit_scratch", "10gest", [f"data_dir={mat_dir}", *TINY, "train.precision=bf16"])
    with pytest.raises(ValueError, match="bf16"):
        train_vit.run_vit(cfg, "scratch", out)
    assert not out.exists() or not any(out.iterdir())


def test_configs_default_to_auto_precision():
    for name in ("vit_google", "vit_scratch"):
        assert load_config(CONFIGS, name, "10gest", [])["train"]["precision"] == "auto"


def test_resume_keeps_the_history_columns_consistent(mat_dir, tmp_path, monkeypatch):
    full = _run("scratch", "10gest", mat_dir, tmp_path / "full", *AUG)
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 3)
    assert main([*RESUME, str(run)]) == 0
    rows = _history(run)
    assert list(rows[0]) == list(_history(full)[0]) and all(list(r) == list(rows[0]) for r in rows)
    assert all(r["epoch_time_s"] != "" for r in rows)


def test_resume_from_a_checkpoint_without_cost_columns_fills_them_empty(mat_dir, tmp_path, monkeypatch):
    import torch

    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 3)
    ckpt = torch.load(run / "last.pth", weights_only=True)
    for r in ckpt["history"]:
        for k in COST_COLUMNS:
            r.pop(k)
    torch.save(ckpt, run / "last.pth")
    assert main([*RESUME, str(run)]) == 0
    rows = _history(run)
    assert all(list(r) == list(rows[0]) and list(r)[-3:] == [*COST_COLUMNS] for r in rows)
    assert [r["epoch_time_s"] for r in rows[:2]] == ["", ""] and rows[2]["epoch_time_s"] != ""


def test_resume_fills_only_the_missing_peak_reserved_column(mat_dir, tmp_path, monkeypatch):
    import torch

    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 3)
    ckpt = torch.load(run / "last.pth", weights_only=True)
    for r in ckpt["history"]:  # a checkpoint from before peak_reserved_mb existed
        r.pop("peak_reserved_mb")
    torch.save(ckpt, run / "last.pth")
    assert main([*RESUME, str(run)]) == 0
    rows = _history(run)
    assert all(list(r) == list(rows[0]) and list(r)[-3:] == [*COST_COLUMNS] for r in rows)
    assert all(r["epoch_time_s"] != "" for r in rows) and [r["peak_reserved_mb"] for r in rows] == [""] * 3


def test_resume_rejects_a_precision_change(mat_dir, tmp_path, monkeypatch):
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 2)
    cfg = yaml.safe_load((run / "config.resolved.yaml").read_text())
    monkeypatch.setattr(train_vit, "resolve_precision", lambda name, device: "bf16")
    with pytest.raises(train_vit.ResumeError, match=r"precision.*'fp32'.*'bf16'.*auto.*cannot be overridden"):
        train_vit.run_vit(cfg, "scratch", tmp_path / "x", resume_dir=run)


def test_resume_tolerates_a_checkpoint_without_precision(mat_dir, tmp_path, monkeypatch):
    from emg_gesture.checkpoint import load_last, save_last

    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 2)
    ckpt = load_last(run / "last.pth")
    assert ckpt["meta"]["precision"] == "fp32"
    del ckpt["meta"]["precision"]  # a checkpoint from before the key existed
    save_last(run / "last.pth", {k: v for k, v in ckpt.items() if k != "version"})
    assert main([*RESUME, str(run)]) == 0
    assert _metrics(run)["precision"] == "fp32"


# --- 7. early stopping, 8. pinned device, 9. pinned HF revision (docs/plans/pre-training-fixes.md) ---
SHA = "b4569560a39a0f1af58e3ddaf17facf20ab919b0"


def _scripted_val(monkeypatch, accs):
    """Make every validation pass return the next scripted (loss, accuracy); training stays real."""
    it = iter([(1.0, a) for a in accs])
    monkeypatch.setattr(train_vit, "_evaluate_epoch", lambda tr, loader: next(it))


def _fit_tiny(tcfg, tmp_path):
    import torch

    model = train_vit.build_vit("scratch", 3, TINY_MODEL)
    x, y = torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 2, 0])
    return train_vit.fit(
        model, [(x, y)], [(x, y)], {"lr": 1e-3, **tcfg}, torch.device("cpu"), lambda t: t, tmp_path / "b.pth"
    )


def test_early_stopping_stops_after_patience_epochs_without_improvement(monkeypatch, tmp_path):
    _scripted_val(monkeypatch, [0.5, 0.6, 0.55, 0.5, 0.9, 0.9])  # best at epoch 2, then two worse epochs
    hist, best = _fit_tiny({"epochs": 6, "early_stopping": {"patience": 2}}, tmp_path)
    assert best == 2 and len(hist) == 4  # stops after epoch 4: epochs 3 and 4 did not improve


def test_early_stopping_counts_only_is_better_improvements(monkeypatch, tmp_path):
    # equal accuracy with a lower loss is an improvement, equal accuracy with a higher loss is not
    losses = iter([(1.0, 0.5), (0.9, 0.5), (0.95, 0.5), (0.95, 0.5)])
    monkeypatch.setattr(train_vit, "_evaluate_epoch", lambda tr, loader: next(losses))
    hist, best = _fit_tiny({"epochs": 6, "early_stopping": {"patience": 2}}, tmp_path)
    assert best == 2 and len(hist) == 4


@pytest.mark.parametrize(
    "tcfg", [{}, {"early_stopping": None}, {"early_stopping": {}}, {"early_stopping": {"patience": None}}]
)
def test_early_stopping_is_off_by_default(monkeypatch, tmp_path, tcfg):
    _scripted_val(monkeypatch, [0.9, 0.5, 0.4, 0.3, 0.2])  # never improves after epoch 1
    hist, best = _fit_tiny({"epochs": 5, **tcfg}, tmp_path)
    assert best == 1 and len(hist) == 5


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True])
def test_early_stopping_rejects_a_bad_patience(bad):
    with pytest.raises(ValueError, match="patience"):
        train_vit.early_stopping_patience({"early_stopping": {"patience": bad}})


def test_both_configs_keep_early_stopping_off_and_google_pins_the_revision():
    for name in ("vit_google", "vit_scratch"):
        cfg = load_config(CONFIGS, name, "10gest", [])
        assert cfg["train"]["early_stopping"] == {"patience": None}
    assert load_config(CONFIGS, "vit_google", "10gest", [])["model"]["revision"] == SHA
    assert "revision" not in load_config(CONFIGS, "vit_scratch", "10gest", [])["model"]


def test_run_records_stopped_early_and_stop_epoch(mat_dir, tmp_path, monkeypatch):
    _scripted_val(monkeypatch, [0.9, 0.5, 0.4, 0.3, 0.2, 0.1])
    run = _run("scratch", "10gest", mat_dir, tmp_path / "runs", "train.epochs=6", "train.early_stopping.patience=2")
    m = _metrics(run)
    assert m["stopped_early"] is True and m["stop_epoch"] == 3 and m["epochs"] == 3 and m["best_epoch"] == 1
    assert len(_history(run)) == 3


def test_run_without_early_stopping_records_not_stopped(mat_dir, tmp_path):
    m = _metrics(_run("scratch", "10gest", mat_dir, tmp_path / "runs"))
    assert m["stopped_early"] is False and m["stop_epoch"] is None and m["epochs"] == 3


def test_patience_state_survives_a_resume(mat_dir, tmp_path, monkeypatch):
    # best at epoch 1; the crash hits epoch 3, so the counter (2 worse epochs needed) is rebuilt from best_epoch
    extra = ("train.epochs=6", "train.early_stopping.patience=2")
    _scripted_val(monkeypatch, [0.9, 0.5])
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 3, *extra)
    assert len(_history(run)) == 2
    _scripted_val(monkeypatch, [0.4])  # epoch 3 is the 2nd epoch without improvement -> stop there
    assert main([*RESUME, str(run)]) == 0
    m = _metrics(run)
    assert m["stopped_early"] is True and m["stop_epoch"] == 3 and m["best_epoch"] == 1
    assert m["resumed_from_epoch"] == 2 and len(_history(run)) == 3


def test_resume_after_the_stopping_epoch_goes_straight_to_evaluation(mat_dir, tmp_path, monkeypatch):
    extra = ("train.epochs=6", "train.early_stopping.patience=1")
    _scripted_val(monkeypatch, [0.9, 0.5])  # stops after epoch 2, then the test evaluation crashes
    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "predict", 1, *extra)
    assert len(_history(run)) == 2 and not (run / "metrics.json").exists()
    trained = []
    real = train_vit._train_one_epoch
    monkeypatch.setattr(train_vit, "_train_one_epoch", lambda *a, **k: trained.append(1) or real(*a, **k))
    assert main([*RESUME, str(run)]) == 0
    m = _metrics(run)
    assert trained == [] and m["stopped_early"] is True and m["stop_epoch"] == 2 and m["resumed_from_epoch"] == 2


def test_patience_reached_on_the_last_epoch_is_not_an_early_stop(mat_dir, tmp_path, monkeypatch):
    _scripted_val(monkeypatch, [0.9, 0.5, 0.4])  # 2 worse epochs, but epoch 3 is also the last one
    run = _run("scratch", "10gest", mat_dir, tmp_path / "runs", "train.epochs=3", "train.early_stopping.patience=2")
    m = _metrics(run)
    assert m["stopped_early"] is False and m["stop_epoch"] is None and m["epochs"] == 3


def test_resume_rejects_a_changed_model_revision(mat_dir, tmp_path, monkeypatch):
    from emg_gesture.checkpoint import load_last, save_last

    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 2)
    ckpt = load_last(run / "last.pth")
    assert ckpt["meta"]["model_revision"] is None  # scratch has no pretrained revision
    ckpt["meta"]["model_revision"] = SHA  # as if the checkpoint was made under a pinned revision
    save_last(run / "last.pth", {k: v for k, v in ckpt.items() if k != "version"})
    cfg = yaml.safe_load((run / "config.resolved.yaml").read_text())
    with pytest.raises(train_vit.ResumeError, match=r"model_revision.*cannot be changed"):
        train_vit.run_vit(cfg, "scratch", tmp_path / "x", resume_dir=run)


def test_resume_tolerates_a_checkpoint_without_model_revision(mat_dir, tmp_path, monkeypatch, caplog):
    from emg_gesture.checkpoint import load_last, save_last

    run = _crash_run(mat_dir, tmp_path / "crashed", monkeypatch, "_train_one_epoch", 2)
    ckpt = load_last(run / "last.pth")
    del ckpt["meta"]["model_revision"]  # a checkpoint from before the key existed
    save_last(run / "last.pth", {k: v for k, v in ckpt.items() if k != "version"})
    with caplog.at_level("WARNING", logger="emg_gesture"):
        assert main([*RESUME, str(run)]) == 0
    assert "no model_revision" in caplog.text


def test_fit_trains_the_bare_single_device_model(monkeypatch, tmp_path):
    import torch

    def no_dp(*a, **k):
        raise AssertionError("DataParallel must not be used")

    monkeypatch.setattr(torch.nn, "DataParallel", no_dp)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    seen, real = [], train_vit._train_one_epoch
    monkeypatch.setattr(train_vit, "_train_one_epoch", lambda tr, loader: seen.append(tr.model) or real(tr, loader))
    model = train_vit.build_vit("scratch", 3, TINY_MODEL)
    x, y = torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 2, 0])
    train_vit.fit(
        model, [(x, y)], [(x, y)], {"epochs": 1, "lr": 1e-3}, torch.device("cpu"), lambda t: t, tmp_path / "b.pth"
    )
    assert seen == [model] and isinstance(seen[0], torch.nn.Module) and type(seen[0]).__name__ != "DataParallel"


def _gpus(monkeypatch, count):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: count > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)


def test_resolve_device_cpu_and_auto(monkeypatch):
    _gpus(monkeypatch, 0)
    assert str(train_vit.resolve_device("cpu")) == "cpu"
    assert str(train_vit.resolve_device("auto")) == "cpu" and str(train_vit.resolve_device(None)) == "cpu"
    _gpus(monkeypatch, 2)
    assert str(train_vit.resolve_device("auto")) == "cuda:0"  # pinned to one GPU, never "all of them"
    assert str(train_vit.resolve_device("cpu")) == "cpu"


def test_resolve_device_cuda_pins_an_index(monkeypatch):
    _gpus(monkeypatch, 2)
    assert str(train_vit.resolve_device("cuda")) == "cuda:0"
    assert str(train_vit.resolve_device("cuda:0")) == "cuda:0"
    assert str(train_vit.resolve_device("cuda:1")) == "cuda:1"


def test_resolve_device_cuda_without_cuda_is_an_error_not_a_cpu_fallback(monkeypatch):
    _gpus(monkeypatch, 0)
    for name in ("cuda", "cuda:0"):
        with pytest.raises(RuntimeError, match=r"CUDA is not available.*device=cpu"):
            train_vit.resolve_device(name)


def test_resolve_device_index_out_of_range(monkeypatch):
    _gpus(monkeypatch, 1)
    with pytest.raises(RuntimeError, match=r"cuda:1.*1 CUDA device.*cuda:0\.\.cuda:0"):
        train_vit.resolve_device("cuda:1")


@pytest.mark.parametrize("bad", ["gpu", "cuda:", "cuda:-1", "cuda:x", "CUDA", "cuda:0:1", ""])
def test_resolve_device_rejects_malformed_names(bad):
    with pytest.raises(ValueError, match="auto, cpu, cuda or cuda:N"):
        train_vit.resolve_device(bad)


def test_run_vit_resolves_the_device_before_data_or_run_dir(mat_dir, tmp_path, monkeypatch):
    _gpus(monkeypatch, 0)

    def boom(cfg):
        raise AssertionError("data must not be loaded before the device is resolved")

    monkeypatch.setattr(train_vit, "prepare_data", boom)
    out = tmp_path / "runs"
    for device in ("cuda", "cuda:1", "gpu"):
        cfg = load_config(CONFIGS, "vit_scratch", "10gest", [f"data_dir={mat_dir}", *TINY, f"device={device}"])
        with pytest.raises((RuntimeError, ValueError), match="device"):
            train_vit.run_vit(cfg, "scratch", out)
    assert not out.exists() or not any(out.iterdir())


def test_cuda_requested_on_a_cpu_only_machine_fails_through_the_cli(mat_dir, tmp_path, monkeypatch):
    _gpus(monkeypatch, 0)
    with pytest.raises(RuntimeError, match="device=cuda.*not available"):
        main(_argv("scratch", "10gest", mat_dir, tmp_path / "runs", "device=cuda"))
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_metrics_record_the_device_and_versions(mat_dir, tmp_path):
    import torch

    m = _metrics(_run("scratch", "10gest", mat_dir, tmp_path / "runs"))
    assert m["device"] == "cpu" and m["device_name"] == "cpu"
    assert m["torch_version"] == str(torch.__version__) and m["cuda_version"] is None
    assert m["model_revision"] is None  # scratch has no pretrained revision


def test_device_info_names_the_cuda_device(monkeypatch):
    import types

    import torch

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: f"Fake GPU {d.index}")
    info = train_vit.device_info(types.SimpleNamespace(type="cuda", index=1))
    assert info["device_name"] == "Fake GPU 1"


def test_cuda_rng_restore_warns_when_the_device_count_differs(monkeypatch, caplog):
    import torch

    from emg_gesture import checkpoint

    state = checkpoint.rng_state(None, False)
    state["cuda"] = [torch.get_rng_state(), torch.get_rng_state()]  # saved on a 2-GPU machine
    _gpus(monkeypatch, 1)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda s: pytest.fail("must not restore a mismatch"))
    with caplog.at_level("WARNING", logger="emg_gesture"):
        checkpoint.restore_rng(state)
    assert "2 device(s) but 1 are available" in caplog.text


class _FakeProc:
    image_mean, image_std, size = [0.1, 0.2, 0.3], [0.4, 0.5, 0.6], {"height": 224, "width": 224}


def _spy_pretrained(monkeypatch):
    import transformers

    calls = {"model": [], "proc": []}
    sentinel = object()

    def model(name, **kw):
        calls["model"].append((name, kw))
        return sentinel

    def proc(name, **kw):
        calls["proc"].append((name, kw))
        return _FakeProc()

    monkeypatch.setattr(transformers.ViTForImageClassification, "from_pretrained", staticmethod(model))
    monkeypatch.setattr(transformers.ViTImageProcessor, "from_pretrained", staticmethod(proc))
    return calls, sentinel


def test_revision_is_passed_to_the_model_and_the_image_processor(monkeypatch):
    calls, sentinel = _spy_pretrained(monkeypatch)
    cfg = {"pretrained": True, "name": "google/vit-base-patch16-224-in21k", "revision": SHA, "image_size": 224}
    assert train_vit.build_vit("google", 4, cfg) is sentinel
    train_vit.make_preprocessor("google", cfg)
    ((name, kw),) = calls["model"]
    assert kw == {"revision": SHA, "num_labels": 4} and name == cfg["name"]
    assert calls["proc"] == [(cfg["name"], {"revision": SHA})]
    assert cfg["revision"] == SHA  # the caller's dict is not consumed


def test_pretrained_without_a_revision_is_an_error(monkeypatch):
    calls, _ = _spy_pretrained(monkeypatch)
    for cfg in ({"pretrained": True}, {"pretrained": True, "revision": None}, {"pretrained": True, "revision": ""}):
        with pytest.raises(ValueError, match="model.revision"):
            train_vit.build_vit("google", 4, cfg)
        with pytest.raises(ValueError, match="model.revision"):
            train_vit.make_preprocessor("google", cfg)
    assert calls == {"model": [], "proc": []}  # nothing was downloaded


@pytest.mark.parametrize("bad", ["main", "v1.0", SHA[:39], SHA + "0", SHA.upper(), "g" * 40, 12345, " " + SHA])
def test_a_revision_that_is_not_a_full_hex_sha_is_rejected(monkeypatch, bad):
    calls, _ = _spy_pretrained(monkeypatch)
    cfg = {"pretrained": True, "revision": bad}
    with pytest.raises(ValueError, match="40-character"):
        train_vit.build_vit("google", 4, cfg)
    with pytest.raises(ValueError, match="40-character"):
        train_vit.make_preprocessor("google", cfg)
    assert calls == {"model": [], "proc": []}


@pytest.mark.parametrize("bad", ["main", SHA[:39], SHA.upper(), None])
def test_model_revision_never_returns_an_unvalidated_value(bad):
    from emg_gesture.vit_model import model_revision

    assert model_revision("google", {"pretrained": True, "revision": SHA}) == SHA
    assert model_revision("scratch", {"revision": bad}) is None
    assert model_revision("google", {"pretrained": False, "revision": bad}) is None
    with pytest.raises(ValueError, match="40-character"):
        model_revision("google", {"pretrained": True, "revision": bad})


def test_random_init_needs_no_revision_and_never_downloads(monkeypatch):
    calls, _ = _spy_pretrained(monkeypatch)
    cfg = {**TINY_MODEL, "pretrained": False}
    train_vit.build_vit("google", 4, {**cfg, "revision": SHA})  # a stray revision is not passed to ViTConfig
    train_vit.build_vit("scratch", 4, {**TINY_MODEL})
    train_vit.make_preprocessor("google", cfg)
    assert calls == {"model": [], "proc": []}


def test_metrics_record_the_model_revision(mat_dir, tmp_path, monkeypatch):
    from emg_gesture import vit_model

    seen = []
    monkeypatch.setattr(
        train_vit,
        "build_vit",
        lambda mode, n, cfg: seen.append(cfg.get("revision")) or vit_model.build_vit("scratch", n, TINY_MODEL),
    )
    monkeypatch.setattr(train_vit, "make_preprocessor", lambda mode, cfg: lambda x: x)
    run = _run("google", "10gest", mat_dir, tmp_path / "runs", "model.pretrained=true", f"model.revision={SHA}")
    assert _metrics(run)["model_revision"] == SHA and seen == [SHA]
    run2 = _run("google", "10gest", mat_dir, tmp_path / "runs2", "model.pretrained=false")
    assert _metrics(run2)["model_revision"] is None


def test_vit_channel_count_mismatch_fails_before_any_run_directory(mat_dir, tmp_path):
    argv = [
        "vit-scratch",
        "--task",
        "10gest",
        "--config-dir",
        str(CONFIGS),
        "--out-dir",
        str(tmp_path / "runs"),
        "--set",
        f"data_dir={mat_dir}",
        *[x for t in TINY for x in ("--set", t)],
        "--set",
        "expected_channels=28",
    ]
    with pytest.raises(ValueError, match="convert with --channels"):
        main(argv)
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())
