"""Tests for scripts/prepare_folders.py on a tiny synthetic tree."""

import errno
import importlib.util
import os
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "prepare_folders", Path(__file__).resolve().parents[1] / "scripts" / "prepare_folders.py"
)
pf = importlib.util.module_from_spec(_spec)
sys.modules["prepare_folders"] = pf
_spec.loader.exec_module(pf)


def _touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


@pytest.fixture()
def src(tmp_path):
    root = tmp_path / "src"
    for pid in (1, 2, 11, 18):
        for g in (1, 3, 5, 8, 16):
            _touch(root / f"session1_participant{pid}_gesture{g}_trial1.mat")
            _touch(root / f"session2_participant{pid}_gesture{g}_trial1.mat")
            _touch(root / f"session3_participant{pid}_gesture{g}_trial1.mat")
    (root / "session3_participant99_dir").mkdir()
    return root


def test_10gest_flat_mat_all_sessions(src):
    files = pf.select_files(src, "10gest")
    assert len(files) == 3 * 4 * 4  # sessions 1-3 x participants x gestures 1,5,8,16 (3 is not in the set)
    assert all(f.suffix == ".mat" for f in files)
    assert {f.name.split("_")[0] for f in files} == {"session1", "session2", "session3"}


def test_5gest_flat_mat(src):
    files = pf.select_files(src, "5gest")
    assert {pf._token_int(f, "gesture") for f in files} == {5, 8, 16}
    assert all(f.suffix == ".mat" for f in files)


def test_17participants_cap(src):
    files = pf.select_files(src, "17participants")
    assert {pf._token_int(f, "participant") for f in files} == {1, 2, 11}
    assert {pf._token_int(f, "gesture") for f in files} == {1, 5, 8, 16}


def test_10part_and_5part_all_gestures_skip_dirs(src):
    assert len(pf.select_files(src, "10part")) == 2 * 5  # participants 1, 2
    assert len(pf.select_files(src, "5part")) == 2 * 5


def test_17participants_without_id_raises(src):
    _touch(src / "weird_gesture5.mat")
    with pytest.raises(ValueError):
        pf.select_files(src, "17participants")


def test_copy_not_move_and_refuse_nonempty(src, tmp_path):
    dest = tmp_path / "out"
    args = ["--source-dir", str(src), "--dest-dir", str(dest), "--task", "5gest"]
    assert pf.main(args) == 0
    out = dest / "s1_s2_s3_matfiles_5gest"
    assert len(list(out.iterdir())) == 4 * 3 * 3
    assert (src / "session3_participant1_gesture5_trial1.mat").exists()
    assert pf.main(args) == 1
    assert pf.main([*args, "--force"]) == 0


def test_dry_run_creates_nothing(src, tmp_path):
    dest = tmp_path / "out"
    assert pf.main(["--source-dir", str(src), "--dest-dir", str(dest), "--dry-run"]) == 0
    assert not dest.exists()


def test_all_creates_every_folder(src, tmp_path):
    dest = tmp_path / "out"
    assert pf.main(["--source-dir", str(src), "--dest-dir", str(dest)]) == 0
    assert {p.name for p in dest.iterdir()} == {t.folder for t in pf.TASKS.values()}


def test_link_hardlinks_instead_of_copying(src, tmp_path):
    dest = tmp_path / "out"
    assert pf.main(["--source-dir", str(src), "--dest-dir", str(dest), "--task", "5gest", "--link"]) == 0
    out = dest / "s1_s2_s3_matfiles_5gest"
    names = sorted(p.name for p in out.iterdir())
    assert len(names) == 4 * 3 * 3
    assert all((out / n).samefile(src / n) for n in names)
    assert all(os.stat(out / n).st_nlink >= 2 for n in names)


def test_default_still_copies(src, tmp_path):
    dest = tmp_path / "out"
    assert pf.main(["--source-dir", str(src), "--dest-dir", str(dest), "--task", "5gest"]) == 0
    name = "session3_participant1_gesture5_trial1.mat"
    assert not (dest / "s1_s2_s3_matfiles_5gest" / name).samefile(src / name)


def test_link_dry_run_creates_nothing(src, tmp_path, capsys):
    dest = tmp_path / "out"
    assert pf.main(["--source-dir", str(src), "--dest-dir", str(dest), "--dry-run", "--link"]) == 0
    assert not dest.exists() and "(dry run)" in capsys.readouterr().out


def test_link_force_replaces_existing_files(src, tmp_path):
    dest = tmp_path / "out"
    args = ["--source-dir", str(src), "--dest-dir", str(dest), "--task", "5gest", "--link"]
    assert pf.main(args) == 0
    assert pf.main(args) == 1  # non-empty destination
    assert pf.main([*args, "--force"]) == 0
    d = dest / "s1_s2_s3_matfiles_5gest"
    for f in pf.select_files(src, "5gest"):
        assert (d / f.name).samefile(f)  # replaced by a fresh hardlink, not left stale
    assert not list(d.glob("*.linktmp"))
    stale = d / pf.select_files(src, "5gest")[0].name
    stale.unlink()
    stale.write_bytes(b"stale regular file")  # a leftover non-link file is replaced too
    assert pf.main([*args, "--force"]) == 0
    assert stale.samefile(pf.select_files(src, "5gest")[0])


def test_copy_force_over_hardlinked_files_does_not_raise(src, tmp_path):
    dest = tmp_path / "out"
    base = ["--source-dir", str(src), "--dest-dir", str(dest), "--task", "5gest"]
    assert pf.main([*base, "--link"]) == 0
    assert pf.main([*base, "--force"]) == 0  # copy over hardlinks: unlink first, no SameFileError
    first = pf.select_files(src, "5gest")[0]
    assert not (dest / "s1_s2_s3_matfiles_5gest" / first.name).samefile(first)


def test_link_across_volumes_gives_a_clear_error(src, tmp_path, monkeypatch, capsys):
    def cross_volume(a, b):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(pf.os, "link", cross_volume)
    args = ["--source-dir", str(src), "--dest-dir", str(tmp_path / "out"), "--task", "5gest", "--link"]
    assert pf.main(args) == 1
    err = capsys.readouterr().err
    assert "same volume" in err and "drop --link" in err
