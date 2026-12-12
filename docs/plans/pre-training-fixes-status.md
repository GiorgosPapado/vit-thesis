# Pre-training fixes: status handover

Written 2026-12-12. Branch `pre-training-fixes` (off `wip-2026-12-12`). **Nothing is committed**: all work is in the working tree. Plan: `docs/plans/pre-training-fixes.md`. Source list: `docs/PRE_TRAINING_FIXES.md`. This repo is public: no weights, data or local paths in git.

## Phase status

| Phase | Items | State | Reviews |
|---|---|---|---|
| P1 | 1 (test_size 0.2 everywhere), 2 (decimate x2 ViT input) | Built | ml-systems: no blockers; findings fixed |
| P2 | 4 (resume, `history.csv`, `last.pth`) | Built + review-fix pass | ml-systems + code-review: no blockers; majors fixed |
| P3 | 5 (bf16 autocast, epoch time / peak memory) | Built + review-fix pass | ml-systems + platform: no blockers; native-bf16 check, precision in resume meta fixed |
| P4 | 7 (early stopping), 8 (pinned device, no DataParallel), 9 (HF revision pin) | Built | ml-systems review **in progress when this was written**; result below |
| P5 | 6 (float32 loading), 10 (hardlinks), 3 (code support: `inspect_channels.py`, `expected_channels`, converter float32) | **Not started** | planned: code-reviewer |
| P6 | 11 (docs: handover rewrite, README, runbook M1-M7) | **Not started** | none (docs) |

P4 review result: see the last section.

## Decisions taken (planner defaults, applied without a user reply)

- `last.pth` is deleted after a successful run (`train.keep_last_checkpoint: true` keeps it).
- `--resume` is strict. Only `--set data_dir=<path>` is allowed as an override, so checkpoints work on another PC.
- Resume checks a sha256 of the ordered train/val/test file basenames (`split_sha256`) and the resolved precision; mismatches raise `ResumeError`.
- No `emg-gesture aggregate RUN_DIR...` subcommand yet (follow-up "P2b": a resumed `--seeds` run cannot produce `aggregate.json`).
- ViT configs use `train.precision: auto` (bf16 only on native-bf16 CUDA, else fp32).
- `google/vit-base-patch16-224-in21k` pinned to revision `b4569560a39a0f1af58e3ddaf17facf20ab919b0` (looked up from the Hugging Face model API on 2026-12-12). Needs network or HF cache on first use and on resume.
- `legacy/` and `03_experiments/`: planned to fix README wording only (not `git rm`). Not yet done.
- `expected_channels: 28` as the base default (P5). Not yet done.

## Verification so far (honest)

- Project env (no torch): `pytest` 151 passed, 7 skipped (torch/wfdb tests). ruff clean. `git diff --check` clean (P4 re-check was running when this was written).
- CPU-torch venv (scratchpad, not in repo): full suite 256 passed, 1 skipped (`wfdb` missing) after P4.
- **Never run:** any CUDA path, bf16 on a real GPU, `from_pretrained` with the pinned revision, the real GRABMyo data, `make` targets (`make` not installed here; the Makefile has no `typecheck` or `test-unit` target; mypy not configured).
- Strict ruff (C901 15, PLR0913 8, PLR0915 80) is clean on the touched files. `data.py` has 4 older complexity findings, untouched.

## Gotchas for whoever continues

- **Format-on-edit hook** reformats whole files when the Edit/Write tool touches existing files. Edit existing files via a small Python script instead, then check `git diff -w --stat`.
- **Line endings:** the repo is LF (index and HEAD), `core.autocrlf=false`. Python scripts on Windows must read/write bytes or use `newline=""`, otherwise whole files become CRLF and `git diff --check` fails on every line.
- `git checkout --`, `git reset --hard` and shell redirection into project files are blocked by a guard.
- Init files from `/mlforge:init` (`.claude/`, `CLAUDE.md`, `contracts/`, `*.template`) are applied locally and hidden through `.git/info/exclude`. `.claude/settings.json` holds a local marketplace path: never commit it.
- Untracked new files that must be added when committing: `src/emg_gesture/checkpoint.py`, `vit_data.py`, `vit_model.py`, `vit_outputs.py`, `tests/test_checkpoint.py`, `docs/plans/`, `docs/PRE_TRAINING_FIXES.md`.

## Known open items

- P5 and P6 (above). P6 must also document: `--resume` usage and `--set data_dir=`, `history.csv` columns (`epoch_time_s`, `peak_mem_mb`, `peak_reserved_mb`), MLflow opens a new run on resume, "resume is bit-exact only on CPU with `num_workers=0`", HF cache/offline notes (`HF_HOME`, `HF_HUB_OFFLINE`), early stopping, device setting, the stale comment at `cli.py` ("unlike the ViT input, which is truncated"), README scheduler bullet (legacy behaviour), `legacy/` and `03_experiments/` wording.
- 32 channels would still be truncated after decimate x2 (143,360 fits only 28 channels).
- `scipy.signal.decimate` runs per sample per epoch: measure dataloader throughput at M4; pre-decimate if it is a bottleneck.
- `peak_mem_mb` is allocated memory; use `peak_reserved_mb` for the OOM headroom call at M4.
- The plan's open question 9 (create a `contracts/` directory) and 8 (add `make typecheck` / `make test-unit` and mypy as a separate tooling change) are not decided.

## Manual / NEEDS-HARDWARE / NEEDS-DATA steps (user runs these; see plan M1-M7)

1. Download GRABMyo 1.1.0 (about 9.4 GB), pick the 28 channels (M2), convert (M3).
2. On the RTX 3060: print `torch.__version__`, CUDA version, device name, capability, `resolve_device("cuda")`, `resolve_precision("auto"|"bf16")`. Expected: a `+cu126` build, capability (8, 6), bf16 for both, no CPU-fallback warning. Then a 1-epoch smoke run: `history.csv` has numeric `peak_mem_mb`, `metrics.json` has `precision: bf16`, loss finite.
3. M4: measure batch sizes (vit-google 32, vit-scratch 128 as starting points) on `5gest`, one seed; then M5 commit them and update the `test_train_vit.py` pin.
4. Run the full torch test suite where torch is installed (`make test-all` or `REQUIRE_TORCH=1 pytest`).

## P4 review result

ml-systems-reviewer: **no blockers**; only the P4-related tests were run (38 passed, `REQUIRE_TORCH=1`, CPU torch), not the full file. **Findings not yet fixed** (a P4 fix pass is pending):

- **High:** `vit_model.py:27-34,52,57`: `revision` is only checked for non-emptiness, so a branch name like `main` or a typo passes as a "pin". Fix: require `re.fullmatch(r"[0-9a-f]{40}", rev)` in `_require_revision`, add a test.
- **High (narrow):** `train_vit.py:370-371,460-463`: `model_revision` is not in the resume meta, so editing `model.revision` in the stored config before resuming would silently change the processor mean/std under weights from `last.pth`. Fix: store it in `meta` and compare on resume (tolerate old checkpoints without the key). Device needs no check (precision already blocks a cuda to cpu switch).
- Optional: early stopping counts patience from the last improvement, so a plateau during warmup can end a scratch run before the cosine decay; consider a `min_epochs` guard if it is ever enabled. It is off by default.
- Optional: `_settle_resume_dir` modifies the run dir before `build_vit`; a failed HF download on resume leaves it changed (idempotent, cosmetic). Could build the model first.
- Test gaps: patience triggering on the last epoch (`stopped_early` False, `stop_epoch` None is correct but untested); a non-hex revision.

The pinned sha `b4569560a39a0f1af58e3ddaf17facf20ab919b0` was looked up from the Hugging Face model API on 2026-12-12 for `google/vit-base-patch16-224-in21k` (last modified 2024-02-05). The reviewer could not confirm it offline; the tests only spy on `from_pretrained`, so a real download is still untested.

Checks I re-ran on the P4 tree: ruff clean, `git diff --check` clean, all files LF, project-env pytest 151 passed / 7 skipped. The developer's CPU-torch full run: 256 passed / 1 skipped (`wfdb`).
