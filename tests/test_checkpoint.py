"""Unit tests for emg_gesture.checkpoint: atomic writes, RNG round trip, best-weights recovery, history files.

Needs torch (skipped without it). Run: pytest tests/test_checkpoint.py
"""

import csv
import os
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from emg_gesture import checkpoint  # noqa: E402


def _draw(gen):
    return (
        random.random(),
        random.gauss(0, 1),
        np.random.rand(3).tolist(),
        np.random.randn(3).tolist(),
        torch.rand(3).tolist(),
        torch.rand(2, generator=gen).tolist(),
    )


def test_rng_state_round_trip_through_weights_only_torch_load(tmp_path):
    gen = torch.Generator()
    gen.manual_seed(5)
    random.seed(1)
    random.gauss(0, 1)  # leaves a cached gaussian in the python state
    np.random.seed(2)
    np.random.randn(1)  # and in the numpy state
    torch.manual_seed(3)
    state = checkpoint.rng_state(gen)
    torch.save(state, tmp_path / "rng.pth")
    loaded = torch.load(tmp_path / "rng.pth", weights_only=True)  # rejects numpy objects, so this pins the format
    expected = _draw(gen)
    _draw(gen)  # disturb every stream
    checkpoint.restore_rng(loaded, gen)
    assert _draw(gen) == expected
    assert state["cuda"] is None  # CUDA state is only captured for CUDA runs


def test_atomic_save_keeps_the_old_file_when_the_write_fails(tmp_path, monkeypatch):
    path = tmp_path / "x.pth"
    checkpoint.atomic_save({"v": 1}, path)

    def boom(obj, f):
        f.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(OSError):
        checkpoint.atomic_save({"v": 2}, path)
    monkeypatch.undo()
    assert torch.load(path, weights_only=True) == {"v": 1}
    assert not list(tmp_path.glob("*.tmp"))  # the partial write was removed


def test_stage_save_leaves_no_tmp_when_the_write_fails(tmp_path, monkeypatch):
    def boom(obj, f):
        f.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(OSError):
        checkpoint.stage_save({"v": 1}, tmp_path / "best_model.pth", "epoch3")
    assert not list(tmp_path.iterdir())


def test_atomic_save_leaves_no_tmp_when_the_replace_fails(tmp_path, monkeypatch):
    path = tmp_path / "x.pth"
    checkpoint.atomic_save({"v": 1}, path)

    def boom(src, dst):
        raise OSError("locked")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        checkpoint.atomic_save({"v": 2}, path)
    monkeypatch.undo()
    assert torch.load(path, weights_only=True) == {"v": 1} and not list(tmp_path.glob("*.tmp"))


def test_load_last_rejects_incomplete_or_unknown_checkpoints(tmp_path):
    torch.save({"version": 99}, tmp_path / "a.pth")
    with pytest.raises(ValueError, match="not a usable last.pth"):
        checkpoint.load_last(tmp_path / "a.pth")
    checkpoint.atomic_save({"version": checkpoint.LAST_VERSION, "epoch": 1}, tmp_path / "b.pth")
    with pytest.raises(ValueError, match="missing"):
        checkpoint.load_last(tmp_path / "b.pth")


def _staged(best, epoch, payload):
    tmp = checkpoint.stage_save(payload, best, f"epoch{epoch}")
    assert tmp.name == f"best_model.pth.epoch{epoch}.tmp"
    return tmp


def test_recover_best_commits_the_epoch_recorded_in_last_pth(tmp_path):
    best = tmp_path / "best_model.pth"
    checkpoint.atomic_save({"w": "epoch2"}, best)
    _staged(best, 3, {"w": "epoch3"})  # crash fell between last.pth (epoch 3, best 3) and the commit
    checkpoint.recover_best(best, {"epoch": 3, "best_epoch": 3})
    assert torch.load(best, weights_only=True) == {"w": "epoch3"}
    assert not list(tmp_path.glob("*.tmp"))


def test_recover_best_drops_staged_weights_newer_than_last_pth(tmp_path):
    best = tmp_path / "best_model.pth"
    checkpoint.atomic_save({"w": "epoch2"}, best)
    _staged(best, 3, {"w": "epoch3"})  # last.pth still says epoch 2, best 2: epoch 3 will be repeated
    checkpoint.recover_best(best, {"epoch": 2, "best_epoch": 2})
    assert torch.load(best, weights_only=True) == {"w": "epoch2"}
    assert not list(tmp_path.glob("*.tmp"))


def test_recover_best_ignores_staged_weights_when_last_epoch_was_not_the_best(tmp_path):
    best = tmp_path / "best_model.pth"
    checkpoint.atomic_save({"w": "epoch1"}, best)
    _staged(best, 3, {"w": "stale"})
    checkpoint.recover_best(best, {"epoch": 3, "best_epoch": 1})
    assert torch.load(best, weights_only=True) == {"w": "epoch1"}
    assert not list(tmp_path.glob("*.tmp"))


def test_history_append_and_rewrite(tmp_path):
    path = tmp_path / "history.csv"
    rows = [{"epoch": e, "val_acc": e / 10} for e in (1, 2, 3)]
    for row in rows:
        checkpoint.append_history(path, row)
    with open(path, encoding="utf8") as f:
        assert [int(r["epoch"]) for r in csv.DictReader(f)] == [1, 2, 3]  # one header, three rows
    checkpoint.rewrite_history(path, rows[:2])
    with open(path, encoding="utf8") as f:
        assert [int(r["epoch"]) for r in csv.DictReader(f)] == [1, 2]
    assert not list(tmp_path.glob("*.tmp"))


def test_rewrite_history_failure_leaves_the_old_file_and_no_tmp(tmp_path, monkeypatch):
    path = tmp_path / "history.csv"
    rows = [{"epoch": 1, "val_acc": 0.1}, {"epoch": 2, "val_acc": 0.2}]
    checkpoint.rewrite_history(path, rows)

    def boom(src, dst):
        raise OSError("locked")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        checkpoint.rewrite_history(path, rows[:1])
    monkeypatch.undo()
    with open(path, encoding="utf8") as f:
        assert len(list(csv.DictReader(f))) == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_rewrite_history_with_no_rows_removes_the_file_instead_of_failing(tmp_path):
    path = tmp_path / "history.csv"
    checkpoint.rewrite_history(path, [])  # nothing there: no error
    checkpoint.append_history(path, {"epoch": 1, "val_acc": 0.1})
    checkpoint.rewrite_history(path, [])
    assert not path.exists() and not list(tmp_path.iterdir())
    checkpoint.append_history(path, {"epoch": 1, "val_acc": 0.1})  # header is written again
    with open(path, encoding="utf8") as f:
        assert [r["epoch"] for r in csv.DictReader(f)] == ["1"]
