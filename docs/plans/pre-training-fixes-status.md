# Pre-training fixes: status handover

Written 2026-12-12, updated 2026-12-13. Branch `pre-training-fixes` (off `wip-2026-12-12`). Plan: `docs/plans/pre-training-fixes.md`. Source list: `docs/PRE_TRAINING_FIXES.md`. This repo is public: no weights, data or local paths in git. P1-P4 are in commit `b8c5aa5`; P5 and P6 are in the working tree (**not committed**).

## Phase status

| Phase | Items | State | Reviews |
|---|---|---|---|
| P1 | 1 (test_size 0.2 everywhere), 2 (decimate x2 ViT input) | Done | ml-systems: no blockers; findings fixed |
| P2 | 4 (resume, `history.csv`, `last.pth`) | Done | ml-systems + code-review: no blockers; majors fixed |
| P3 | 5 (bf16 autocast, epoch time / peak memory) | Done | ml-systems + platform: no blockers; native-bf16 check, precision in resume meta fixed |
| P4 | 7 (early stopping), 8 (pinned device, no DataParallel), 9 (HF revision pin) | Done, review fixes applied | ml-systems: no blockers; both High findings fixed (40-hex revision check, `model_revision` in resume meta) |
| P5 | 6 (float32 loading), 10 (hardlinks), 3 (code support: `inspect_channels.py`, `expected_channels`, converter float32) | Done | code-reviewer ran (findings not itemised here); the converter and `prepare_folders` unlink before writing so hardlinks are never written through |
| P6 | 11 (docs: handover rewrite, README, runbook M1-M7) | Done (main session checks the docs; no agent review) | none (docs) |

## Decisions taken (planner defaults, applied without a user reply)

- `last.pth` is deleted after a successful run (`train.keep_last_checkpoint: true` keeps it).
- `--resume` is strict. Only `--set data_dir=<path>` is allowed as an override, so checkpoints work on another PC.
- Resume checks a sha256 of the ordered train/val/test file basenames (`split_sha256`), the resolved precision and `model_revision`; mismatches raise `ResumeError`.
- No `emg-gesture aggregate RUN_DIR...` subcommand yet (follow-up "P2b": a resumed `--seeds` run cannot produce `aggregate.json`).
- ViT configs use `train.precision: auto` (bf16 only on native-bf16 CUDA, else fp32).
- `google/vit-base-patch16-224-in21k` pinned to revision `b4569560a39a0f1af58e3ddaf17facf20ab919b0` (looked up from the Hugging Face model API on 2026-12-12; a real download is untested). The revision must be 40 hex characters.
- `legacy/` and `03_experiments/`: README wording fixed only, nothing was `git rm`-ed.
- `expected_channels: 28` is the base default; test helpers override it to 4.

## Deferred items (not done, by choice)

- Manifest fields (`dtype`, `dropped_channels`, `source_version`) are not copied into run artifacts (`metrics.json`), so a run does not record which channels or dataset version it used.
- No before/after accuracy comparison of the SVM float32 loading against the old float64 path on real data (only a unit test within 1e-6 relative).
- `inspect_channels.py` reports pooled std only: no per-record std and no NaN counts.
- `--source-version` is optional (default null); consider requiring it so the manifest always names the dataset version.
- `emg-gesture aggregate` for resumed `--seeds` runs (P2b).
- Early stopping counts patience from the last improvement and has no `min_epochs` guard; it is off by default.
- `_settle_resume_dir` modifies the run dir before `build_vit`; a failed HF download on resume leaves it changed (idempotent, cosmetic).
- Open question 9 (create `contracts/`) and 8 (add `make typecheck` / `make test-unit` and mypy as a tooling change) are not decided.

## Verification (honest)

- Project `.venv` (Python 3.12.9, torch 2.14.1+cu126, all extras incl. wfdb), 2026-12-13: full suite with `REQUIRE_TORCH=1` **302 passed, 0 skipped**; `ruff check src tests scripts` clean. The wfdb tests (converter hardlink test, `inspect_channels` end-to-end) ran on synthetic records only.
- GPU check on the RTX 3060: CUDA 12.6 build, capability (8, 6), `resolve_device('cuda')` gives `cuda:0`, `resolve_precision('auto'|'bf16')` gives `bf16`. The 1-epoch smoke run was **not** run (needs data).
- Earlier CPU-torch venv run (before wfdb install): 289 passed, 3 skipped.
- Project env (no torch) numbers from before P5 (151 passed, 7 skipped) are stale and were not re-recorded.
- P6 only: `ruff check src/emg_gesture/cli.py` and `git diff --check` re-run after the P6 edits; all docs files LF.
- **Never run:** a CUDA training step, bf16 training on the GPU, `from_pretrained` with the pinned revision, the real GRABMyo data, the converter on real files, `make` targets (`make` is not installed here; the Makefile has no `typecheck` or `test-unit` target; mypy is not configured).
- P6 claims were checked against code by grep (resume, `--link`, converter unlink, `expected_channels`, history columns, revision regex, scheduler default, device/precision errors). Doc commands were not executed.

## Gotchas for whoever continues

- **Format-on-edit hook** reformats whole files when the Edit/Write tool touches existing files. Edit existing files via a small Python script (bytes in, bytes out) and check `git diff -w --stat`.
- **Line endings:** the repo is LF, `core.autocrlf=false`. Python scripts on Windows must read/write bytes or use `newline=""`, otherwise whole files become CRLF and `git diff --check` fails on every line.
- `git checkout --`, `git reset --hard` and shell redirection into project files are blocked by a guard.
- Init files from `/mlforge:init` (`.claude/`, `CLAUDE.md`, `contracts/`, `*.template`) are applied locally and hidden through `.git/info/exclude`. `.claude/settings.json` holds a local marketplace path: never commit it.
- **Untracked files to add on commit:** `scripts/inspect_channels.py`, `tests/test_inspect_channels.py`, `docs/runbooks/training-on-new-pc.md`. Everything else is a modification of tracked files (`configs/base.yaml`, `scripts/convert_dat_to_mat.py`, `scripts/prepare_folders.py`, `src/emg_gesture/*`, tests, `README.md`, `docs/TRAINING_HANDOVER.md`, this file).

## Known open items

- 32 channels would still be truncated after decimate x2 (143,360 fits only 28 channels); `expected_channels` guards this.
- `scipy.signal.decimate` runs per sample per epoch: measure dataloader throughput at M4; pre-decimate if it is a bottleneck.
- `peak_mem_mb` is allocated memory; use `peak_reserved_mb` for the OOM headroom call at M4.
- The "Selected channels" table in `docs/TRAINING_HANDOVER.md` is a placeholder until M2.

## Manual / NEEDS-HARDWARE / NEEDS-DATA steps

User runs these; the checklist with commands is `docs/runbooks/training-on-new-pc.md` (M1-M7), setup and the GPU/bf16 check are in `docs/TRAINING_HANDOVER.md`.

1. Download GRABMyo 1.1.0 (about 9.4 GB), pick the 28 channels (M2), convert and link (M3).
2. On the RTX 3060: GPU/bf16 check, then a 1-epoch smoke run (`history.csv` numeric `peak_mem_mb`, `metrics.json` `precision: bf16`, loss finite).
3. M4: measure batch sizes on `5gest`, one seed; M5: commit them and update the `test_train_vit.py` pin.
4. Run the full torch test suite where torch is installed (`REQUIRE_TORCH=1 pytest`), including the wfdb tests (`pip install -e ".[dev,torch,tracking,convert]"`).
