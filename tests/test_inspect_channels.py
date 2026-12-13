"""Tests for scripts/inspect_channels.py.

Pure: the per-channel summary and the record picking (numpy only). Needs ``wfdb`` (skipped with a reason
otherwise): the end-to-end run on synthetic records written with ``wfdb.wrsamp``.
Run: ``pytest tests/test_inspect_channels.py``.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "inspect_channels", Path(__file__).resolve().parents[1] / "scripts" / "inspect_channels.py"
)
ic = importlib.util.module_from_spec(_spec)
sys.modules["inspect_channels"] = ic
_spec.loader.exec_module(ic)

NAMES = ["a", "b", "c", "d"]


def _signals(zero=(1, 3), n=3, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x = rng.normal(size=(200, 4))
        x[:, list(zero)] = 0.0
        out.append(x)
    return out


def test_summarise_flags_zeroed_channels():
    rows = ic.summarise(_signals(), NAMES, 0.01)
    assert [r["index"] for r in rows] == [0, 1, 2, 3] and [r["sig_name"] for r in rows] == NAMES
    assert [r["near_zero_variance"] for r in rows] == [False, True, False, True]
    assert rows[0]["std"] == pytest.approx(1.0, abs=0.15) and rows[1]["std"] == 0.0


def test_summarise_flags_a_tiny_but_not_exactly_zero_channel():
    sigs = _signals(zero=())
    for s in sigs:
        s[:, 2] *= 1e-6
    rows = ic.summarise(sigs, NAMES, 0.01)
    assert [r["near_zero_variance"] for r in rows] == [False, False, True, False]


def test_pick_records_is_even_and_deterministic():
    recs = [Path(f"r{i}") for i in range(10)]
    assert ic.pick_records(recs, 20) == recs
    assert ic.pick_records(recs, 5) == [recs[0], recs[2], recs[4], recs[6], recs[8]]
    with pytest.raises(ValueError, match="n-records"):
        ic.pick_records(recs, 0)


def test_cli_prints_json_on_stdout_and_writes_nothing(tmp_path, capsys):
    wfdb = pytest.importorskip("wfdb", reason="wfdb is needed to write the synthetic records (pip install wfdb)")
    src = tmp_path / "src"
    src.mkdir()
    for k, sig in enumerate(_signals(n=3)):
        wfdb.wrsamp(
            f"rec{k}", fs=2048, units=["mV"] * 4, sig_name=NAMES, p_signal=sig, fmt=["16"] * 4, write_dir=str(src)
        )
    before = sorted(p.name for p in tmp_path.rglob("*"))
    assert ic.main(["--source-dir", str(src), "--n-records", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["n_records_read"] == 2 and report["source_records_found"] == 3 and report["n_channels"] == 4
    assert [c["sig_name"] for c in report["channels"]] == NAMES
    assert report["near_zero_variance_indices"] == [1, 3]
    assert sorted(p.name for p in tmp_path.rglob("*")) == before  # nothing written


def test_cli_errors_cleanly_without_records(tmp_path, capsys):
    pytest.importorskip("wfdb", reason="wfdb is needed to read records (pip install wfdb)")
    assert ic.main(["--source-dir", str(tmp_path)]) == 1
    assert "no .hea/.dat records" in capsys.readouterr().err
