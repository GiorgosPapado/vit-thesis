## Plan: pre-training fixes (docs/PRE_TRAINING_FIXES.md items 1-11)

Full form: it changes the ViT model input, split sizes, checkpoint and resume state, and several run-artifact and config contracts.
Branch: a new branch off `wip-2026-12-12`. The repo is public, so no weights, data, `runs/`, manifests or local paths go into git.

### Objective
Make the repo safe to start the GRABMyo training campaign on the RTX 3060 (sm_86, single GPU, 63 GB RAM):
- every model gets the same test fraction;
- the ViT sees the whole 5 s window (decimate by 2 instead of truncating);
- 500-epoch runs survive a crash (`last.pth`, history written each epoch, `--resume`);
- bf16 autocast, with batch sizes measured and recorded;
- lower SVM RAM use;
- optional early stopping, an explicitly pinned GPU, a pinned HF revision and hardlinked task folders;
- the docs match reality.

Owner decisions and the "Decisions made for you" table in `docs/PRE_TRAINING_FIXES.md` are settled. They are inputs to this plan, not questions.

### Framing
- **Decision supported:** ViT vs SVM comparison for the thesis rerun. Thesis numbers are not reproduced; the README holds no verified numbers.
- **Unit:** one 5 s window (10240 samples at 2048 Hz, 28 channels).
- **Target:** gesture id (`*gest`, `17participants`) or participant id (`*part`).
- **Metric:** test accuracy and macro-F1, mean and std over seeds (`aggregate.json`).
- **Baselines:** SVM rbf + GridSearchCV (main) and linear C=1 (reference).
- **Splits:** `grouped` is primary. `--split session` with `val_sessions=[2]` is secondary, for 10gest/5gest. `*part` stays forced to random.
- **Platforms:** Windows + CUDA (3060) for training, CPU for CI and the SVM.

### Verified code facts (line numbers re-checked on wip-2026-12-12)
- `configs/base.yaml:6` sets `test_size: 0.33`. `svm.yaml` and `features.yaml` inherit it. `vit_google.yaml:2` and `vit_scratch.yaml:2` set 0.2.
- `tests/test_train_vit.py:34-39` pins ViT `test_size==0.2` and batch sizes 32 and 256.
- In `data.py:100-121`, `load_sample` truncates the flattened window to 150,528 values. `image_input_report` (124-150) and `channel_stats` (153) share the same arguments. `load_flattened` (177-179) returns float64.
- `cli.py:171-172` (not ~140): `np.array([...])` over float64 rows.
- `train_vit.py`:
  - `fit` (223-286) writes `history.csv` only after training (377-380);
  - `DataParallel` at 245;
  - `resolve_device` (97-108) warns and **falls back to CPU** when CUDA is requested but missing, which breaks the core invariant;
  - `from_pretrained` (61, 82) has no `revision=`;
  - `run_vit` is close to the 80-statement budget.
- `convert_dat_to_mat.py:107` writes float64. `--channels` already rejects duplicate, negative and out-of-range indices.
- `prepare_folders.py:103` uses `shutil.copy2`.
- README:16 describes `03_experiments/` as "remaining", while `legacy/original_notebooks/` (tracked) holds the notebooks README:219 calls "removed". The README:230 scheduler bullet describes legacy behaviour, but the default is `optimiser_steps`.
- The Makefile has no `test-unit` or `typecheck` target, and mypy is not configured.
- `tests/test_tracking.py:53` contains host paths only as fake rejected URIs, which is fine.

### Reuse Audit
- Reuse:
  - `split_files_info`. The grouped and random first split depends only on `test_size` and `seed`, so the SVM (`val_size=0`) and the ViT get the same test set once `test_size` matches.
  - `image_input_report` and the `metrics.json` `vit_input` block.
  - `Tracker.log_metrics(step=)`, `seed.data_generator`, `is_better`, `scheduler_plan`.
  - The `--set` overrides in `runs.apply_overrides`, and the `--channels` validation in the converter.
  - The test fixtures `conftest.make_mat_files` and `TINY` in `test_train_vit.py`, plus the synthetic `wfdb.wrsamp` records in `test_convert_dat_to_mat.py`.
- To create:
  - checkpoint save/load helpers;
  - a history writer;
  - `scripts/inspect_channels.py`;
  - a `--link` mode in `prepare_folders`.
- There is no `contracts/` directory. The contracts below are informal: config keys, run artifacts and the CLI, documented in the README.

### Contracts Touched (informal; documented in README/configs)
- **Config:** `test_size` 0.33 to 0.2 in `base.yaml`. New keys:
  - `model.decimate` (int; 2 in the ViT configs, 1 = legacy truncation);
  - `train.precision` (`auto|fp32|bf16`);
  - `train.early_stopping.patience` (null = off);
  - `train.keep_last_checkpoint`;
  - `model.revision`;
  - `expected_channels` (28);
  - `fs` (2048, reporting only).
  - `device` accepts `auto|cpu|cuda|cuda:N`, and an unavailable CUDA device is an error.
- **Model input:** the ViT flatten input becomes the anti-aliased, 2x-decimated full window (5120 x 28 = 143,360 values, zero-padded to 150,528). Effective sample rate 1024 Hz, content up to about 512 Hz.
- **Run artifacts:**
  - `history.csv` is written every epoch and gains `epoch_time_s` and `peak_mem_mb`;
  - new `last.pth` (deleted on success unless `keep_last_checkpoint`);
  - `metrics.json` gains `precision`, `batch_size`, `device_name`, `model_revision`, `stopped_early`, `stop_epoch`, `resumed_from_epoch`, and `vit_input.decimate` / `effective_fs`;
  - `vit_input` drops the "truncated" warning for the default settings.
- **Data:** `.mat` files become float32 with 28 channels. `manifest.json` gains `dtype`, `dropped_channels` (index and name) and `source_version`.
- **CLI:**
  - `emg-gesture vit-* --resume RUN_DIR`;
  - `prepare_folders.py --link`;
  - new `scripts/inspect_channels.py`.

### Acceptance Criteria (per item)
1. **Same test fraction.**
   - [ ] `load_config` gives `test_size==0.2` for svm, features, vit_google and vit_scratch on every task.
   - [ ] For a fixed seed, the SVM call path (`val_size=0`) and the ViT call path (`val_size=0.2`) produce identical test indices, and identical test participants in grouped mode, in both grouped and random mode. Test: `tests/test_splits.py::test_all_methods_share_test_set` (parametrised over methods, modes and seeds 1-3).
   - [ ] README notes the change from 0.33 and how to reproduce it (`--set test_size=0.33`).
2. **Decimation.**
   - [ ] With `model.decimate=2`, 28 channels and `target_length=10240`, the flattened content length is 143,360 ≤ 150,528.
   - [ ] `image_input_report` reports `truncated: false`, `time_covered: 1.0`, `decimate: 2` and `effective_fs` (fs/2).
   - [ ] A test on a synthetic 28 x 10240 window shows that the last input time sample (the end of the window) reaches the image, which is not the case with `decimate=1`.
   - [ ] An anti-aliasing test: a 700 Hz tone at fs=2048 is attenuated by at least 20 dB after decimation, while a 100 Hz tone keeps at least 95 % of its amplitude.
   - [ ] `decimate=1` reproduces today's output bit for bit: the existing `test_spectrogram.py:62`-style equality, plus a new one against a stored small expected array.
   - [ ] `channel_stats` and `EMGDataset` thread the parameter through.
   - [ ] A `target_length` too short for `scipy.signal.decimate`'s filtfilt raises a clear `ValueError`.
   - [ ] `decimate` applies to `flatten` only. The spectrogram ignores it, and `vit_input` records that.
4. **Resume and history.**
   - [ ] `history.csv` gets one row per finished epoch, written and flushed before the next epoch starts.
   - [ ] `last.pth` is written atomically (tmp + `os.replace`) after every epoch. It holds the model, optimizer, scheduler, epoch, best val acc, loss and epoch, history, and the python, numpy, torch-CPU, CUDA and DataLoader-generator RNG states. It loads with `torch.load(weights_only=True)`, so numpy RNG state is stored as tensors and lists.
   - [ ] `best_model.pth` is also written atomically.
   - [ ] `--resume RUN_DIR` reloads `config.resolved.yaml` from the run dir. It rejects `--set`, `--seed`, `--seeds` and `--split`, and a task mismatch. It refuses if `metrics.json` already exists, and truncates `history.csv` to the checkpoint epoch.
   - [ ] Test (CPU, `num_workers=0`, augmentation on): an uninterrupted 3-epoch run and a run that crashes after epoch 2 (monkeypatched exception) and is then resumed produce the same `history.csv` (approx 1e-6) and the same `best_epoch` and `test_accuracy`.
   - [ ] If the crash happens after the last epoch but before evaluation, the resume goes straight to evaluation.
   - [ ] On success `last.pth` is removed unless `train.keep_last_checkpoint: true`.
5. **bf16 and batch size.**
   - [ ] `train.precision: auto` means bf16 on CUDA when `torch.cuda.is_bf16_supported()`, otherwise fp32.
   - [ ] Explicit `bf16` on CPU or on an unsupported GPU raises an actionable `ValueError`.
   - [ ] Autocast wraps the forward pass and loss in train, val and `predict`; no GradScaler.
   - [ ] `history.csv` has `epoch_time_s` and `peak_mem_mb` (empty on CPU). `metrics.json` records `precision`, `batch_size` and `scheduler.steps_per_epoch`.
   - [ ] CPU tests pass with `auto` resolving to fp32.
   - [ ] **NEEDS-HARDWARE + NEEDS-DATA:** step M4 below. The batch sizes are then fixed in config together with the `test_train_vit.py:35` pin (old 32/256 → new measured values, listed in the report).
6. **SVM memory.**
   - [ ] `load_flattened` returns float32.
   - [ ] `_run_sklearn` preallocates `np.empty((n, T*C), float32)` through a helper, with no list-of-arrays step.
   - [ ] A test checks dtype and shape, and equality with the previous float64 rows within 1e-6 relative.
   - [ ] `test_cli` reference accuracy still matches.
7. **Early stopping.**
   - [ ] `train.early_stopping.patience: null` (default, also in both ViT configs) changes nothing.
   - [ ] With patience k, training stops after k epochs without an `is_better` improvement, and `metrics.json` records `stopped_early` and `stop_epoch`. Test with monkeypatched `_batch_stats`, as `test_train_vit.py:144` does.
   - [ ] The state survives a resume, because it is derived from `best_epoch`.
8. **Pinned device.**
   - [ ] `device: cuda` or `cuda:N` without CUDA, or with an out-of-range N, raises `RuntimeError` naming the fix. Test with monkeypatched `torch.cuda.is_available` / `device_count`.
   - [ ] `auto` gives `cuda:0` or the CPU, and logs the choice once.
   - [ ] `DataParallel` is removed and training is single-device.
   - [ ] The device is resolved before data loading in `run_vit`.
   - [ ] `metrics.json` records `device_name`, the torch version and the CUDA version.
9. **HF revision.**
   - [ ] `vit_google.yaml` has `model.revision: <commit sha>`, which is passed to both `from_pretrained` calls.
   - [ ] `pretrained: true` with a null revision raises `ValueError`.
   - [ ] `metrics.json` records the revision.
   - [ ] README and the handover document the first-run download, `HF_HOME` and `HF_HUB_OFFLINE=1` afterwards.
   - [ ] A unit test monkeypatches `from_pretrained` and asserts that `revision` was passed.
10. **Disk.**
   - [ ] `prepare_folders.py --link` hardlinks (`os.link`) instead of copying. A cross-volume `OSError` produces a clear error that suggests dropping `--link`. The default stays copy.
   - [ ] Tests: the inode or `samefile` check, and `--dry-run` unchanged.
   - [ ] The converter writes float32 and `manifest.json` gets `dtype`, `dropped_channels` and `source_version` (`--source-version`, default null). A test reads them back.
3. **Channels (code support only).**
   - [ ] `scripts/inspect_channels.py --source-dir RAW --n-records N` prints, as JSON on stdout (no file written), the index, `sig_name` and std of each channel across N records, and flags near-zero-variance channels.
   - [ ] Test on synthetic `wfdb.wrsamp` records with 2 zeroed channels.
   - [ ] `expected_channels: 28` in `base.yaml` is checked on the first file in `_run_sklearn` and `run_vit`, and a mismatch errors with "convert with --channels". The test helpers set `expected_channels=4`.
   - [ ] The handover gets a "Selected channels" table (placeholder, filled at M2).
11. **Docs.**
   - [ ] The handover has:
     - the versioned s3 path;
     - the 9.4 GB raw and about 20 GB float32 sizes, plus task folders, with `--link`;
     - the channel procedure before the first conversion;
     - the HF network/cache needs;
     - the decisions table and `val_sessions=[2]` for session-mode ViT runs;
     - the resume and early-stopping usage;
     - not committing `config.resolved.yaml`, which contains the local `data_dir`.
   - [ ] README:
     - the scheduler bullet is corrected;
     - the truncation bullet says the default is now decimation;
     - the `legacy/` and `03_experiments/` wording matches the tree;
     - the new keys are listed.
- [ ] **All phases:**
  - `make lint` and `make test` pass;
  - `make test-all` (torch) passes where torch is installed;
  - `git diff --check` is clean;
  - mypy is reported as **not run** because it is not configured.

### Risks
- **Split change (1):** SVM test sets change from 33 % to 20 % of participants, so any SVM number computed earlier is not comparable. The README holds no verified numbers; the reproduction route is `--set test_size=0.33`. With few participants, 20 % grouped leaves fewer test participants and a higher variance, so report the mean and std over seeds.
- **Decimation (2):**
  - The ViT input changes for all new runs. Content above about 512 Hz is lost. Surface EMG power is mostly below 500 Hz, but this has not been verified on GRABMyo; state it in the README.
  - The IIR filtfilt adds CPU cost per sample in `__getitem__`; measure it at M4.
  - The zero padding (7168 values) sits at the end of plane 3, so per-plane stats include it, as before.
  - Legacy numbers need `model.decimate=1`.
- **Resume (4):**
  - Exact equality holds only on CPU with `num_workers=0`. On GPU, cuDNN and atomics are nondeterministic, and with workers the per-epoch worker seeds come from the restored generator. Document resume as "statistically equivalent, bit-exact only on CPU".
  - `weights_only=True` rejects numpy objects, hence tensor or list encoding.
  - `last.pth` for vit-google is about 1 GB (model plus AdamW state), which is why it is deleted on success.
  - MLflow opens a new run on resume (same name). Document it.
  - Config drift: resume uses only the stored config.
- **bf16 (5):** numerics differ from the fp32 thesis runs, which is acceptable because nothing is reproduced yet. Batch size changes `steps_per_epoch` and so the LR schedule, so it is recorded. Windows DataLoader workers use spawn, which is fine through the console-script entry.
- **Early stopping (7):** it truncates the cosine schedule (total steps are planned on `epochs`). It is off by default and must stay off for thesis-comparison runs.
- **Pinned device (8):** removing `DataParallel` changes the multi-GPU behaviour the thesis had (2x3090). This is intentional for the single-GPU plan.
- **float32 (6, 10):** PCA and StandardScaler run in float32 and accuracy can move slightly. libsvm upcasts after PCA, which is cheap.
- **Hardlinks (10):** the task folders share inodes with the converted set, so editing one edits both. The files are read-only in use.
- **Public repo:** `runs/` is gitignored. Never commit `last.pth`, `best_model.pth`, `manifest.json` or `config.resolved.yaml`, which hold local paths.

### Reviews
The ViT-training rows of the reference map are closest to "ML pipeline", so `mlforge:ml-systems-reviewer` covers phases P1-P4. `mlforge:code-reviewer` covers the scripts and data plumbing. P3 also runs `/mlforge:portability-check` for CPU vs CUDA. P6 is docs only, reviewed directly by the main session.

### Implementation Order
Each phase is one `mlforge:developer` call. Skills for all phases: the `testing` skill, and `backend-conventions/references/ml-pipelines.md` for the ML-pipeline tests. The `code-quality`, `testing` and `observability` rules load by path.

**P1: items 1 and 2.** Test fraction and decimated ViT input.
- Files: `configs/base.yaml`, `configs/vit_google.yaml`, `configs/vit_scratch.yaml` (`model.decimate: 2`, `fs: 2048`), `src/emg_gesture/data.py` (`load_sample`, `image_input_report`, `channel_stats`, `EMGDataset`), `src/emg_gesture/train_vit.py` (threading the parameter and the warning text only), `tests/test_splits.py`, `tests/test_data.py`, `tests/test_session_split.py` (the `image_input_report` expectations, listing old → new), README Known-limitations bullets for 1 and 2.
- Acceptance: items 1 and 2.
- Reviewer: `mlforge:ml-systems-reviewer`.

**P2: item 4.** Resume and per-epoch history. `Effort: high`, because optimizer, scheduler and RNG restore with crash consistency is subtle.
- Step 1, behaviour-preserving, with tests green before step 2:
  - extract `_make_optimizer_and_scheduler`, `_train_one_epoch`, `_evaluate_epoch` from `fit`;
  - extract `_prepare_data` and `_write_outputs` from `run_vit`, so both stay under the budget.
- Step 2:
  - add `checkpoint.py` (new: `save_last`, `load_last`, `rng_state`, `restore_rng`, atomic write) or keep these in `train_vit.py` if under 600 lines;
  - add the history writer;
  - `run_vit(..., resume_dir=None)`;
  - `cli.py` `--resume` on the vit subparsers (extract `_parse_seeds` from `main` first);
  - `train.keep_last_checkpoint: false` in both ViT configs;
  - tests in `tests/test_train_vit.py` and `tests/test_cli.py`.
- Reviewers: `mlforge:ml-systems-reviewer` + `mlforge:code-reviewer`.

**P3: item 5.** bf16 autocast and measurement fields.
- Files: `train_vit.py` (precision resolution, autocast in train, val and predict, epoch timer, `torch.cuda.reset_peak_memory_stats` and `max_memory_allocated`), both ViT configs (`train.precision: auto`), tests (CPU fp32 path, bf16-on-CPU error, history columns).
- Do not change the batch sizes yet.
- Reviewer: `mlforge:ml-systems-reviewer` and `/mlforge:portability-check` (CPU vs CUDA). **NEEDS-HARDWARE:** the bf16 path is exercised only at M4.

**P4: items 7, 8 and 9.** Training controls.
- Files:
  - `train_vit.py`: early stopping in `fit`; `resolve_device` raises and accepts `cuda:N`; `DataParallel` removed; device resolved first in `run_vit`; `revision=` in `build_vit` and `make_preprocessor`; new metrics fields.
  - `configs/vit_google.yaml` (`revision`), both ViT configs (`early_stopping.patience: null`).
  - Tests for each criterion.
- The commit sha for `google/vit-base-patch16-224-in21k` is needed (open question 4).
- Reviewer: `mlforge:ml-systems-reviewer`.

**P5: items 6, 10 and 3 (code support).** Data pipeline and memory.
- `data.py` (`load_flattened` float32) and `cli.py` (preallocated loader helper, `expected_channels` check shared with `run_vit` via a small helper in `data.py`).
- `scripts/convert_dat_to_mat.py` (float32, manifest fields, `--source-version`).
- New `scripts/prepare_folders.py --link` and new `scripts/inspect_channels.py`.
- `configs/base.yaml` (`expected_channels: 28`).
- Test helpers (`TINY`, `test_cli`, `test_e2e_smoke`, `test_spectrogram`, `test_gridsearch`, `test_features` overrides) and `tests/test_convert_dat_to_mat.py`, `tests/test_prepare_folders.py`, new `tests/test_inspect_channels.py` (skip if wfdb is missing, with a reason).
- Reviewer: `mlforge:code-reviewer`.

**P6: item 11 and the manual runbook.** Docs only.
- `docs/TRAINING_HANDOVER.md` (rewrite of the data, train and keep-the-model sections, plus a "Selected channels" placeholder table and the M1-M7 runbook below), `README.md`.
- `legacy/` is only described, never deleted, unless the user approves (open question 5).
- Reviewer: none (docs only); the main session checks the docs directly.

**Manual / NEEDS-DATA steps (the user runs these after P1-P6; never commit outputs):**
- **M1:** `aws s3 sync --no-sign-request s3://physionet-open/grabmyo/1.1.0/ <RAW>`, then check that the size is about 9.4 GB.
- **M2 (item 3):**
  1. `convert_dat_to_mat.py --source-dir <RAW> --dest-dir <TMP> --flatten --dry-run`. This must list records with no base-name collision.
  2. Convert one record into a scratch dir and check `manifest.json`: `fs==2048`, shape (10240, 32) and `sig_name`.
  3. `inspect_channels.py --source-dir <RAW> --n-records 20`.
  4. Choose the 4 inactive channels by name and near-zero std, then record the 28 kept indices and the 4 dropped names in the handover table (a developer commit).
- **M3:** convert everything with `--channels <28 indices> --source-version 1.1.0`, then `prepare_folders.py --task all --link`. Check `expected_channels` with one `svm --task 5gest` run.
- **M4 (item 5):** on `5gest`, one seed, run `vit-google` with `--set train.batch_size=32` and `vit-scratch` with `--set train.batch_size=128` for 2-3 epochs. Read `peak_mem_mb` and `epoch_time_s`, optionally trying `train.num_workers` 0 and 4. Choose the batch sizes with about 15 % VRAM headroom.
- **M5:** a developer commits the measured batch sizes in the configs and updates the `test_train_vit.py:35` pin.
- **M6:** smoke-test the SVM grid search on 5gest: `svm --task 5gest --set svm.grid_search=true --set svm.grid.kernel=[rbf]`, then the same run with linear C=1 as the reference.
- **M7:** the queue, by task: SVM, then vit-google, then vit-scratch.
  - Use `--seeds 1,2,3`, with grouped as the primary split.
  - Run `--split session --set val_sessions=[2]` for 10gest and 5gest.
  - Resume crashes with `--resume runs/<dir>`.

### Open Questions
1. `expected_channels: 28` as the base default, with every test helper overriding it to 4. The recommended alternative is null, which leaves the guard off by default.
2. Should `last.pth` be deleted after a successful run (proposed, saves about 1 GB per vit-google run) or kept?
3. Should `--resume` be strict, with no overrides at all, or allow extending `train.epochs`? Proposed: strict.
4. The HF commit sha for `google/vit-base-patch16-224-in21k`: may the developer look it up on huggingface.co (network), or will you supply it?
5. `legacy/` and `03_experiments/`: only fix the README wording (proposed), or `git rm` them (they are recoverable from tag `pre-cleanup`)?
6. If a `--seeds 1,2,3` run crashes at seed 2, resuming it loses the automatic `aggregate.json`. Should a small `emg-gesture aggregate RUN_DIR...` subcommand be added, which would be a new P2b?
7. `train.precision: auto` (proposed) or explicit `bf16` in the ViT configs, which would make CPU users override it?
8. The DoD hooks call `make test-unit` and `make typecheck`, which do not exist here, and mypy is not configured. Should they be added in a separate tooling change?
9. Should a `contracts/` directory (data, model, config) be created, or stay with README plus configs as the de-facto contract? Proposed: the latter.

On approval, the `mlforge:developer` agent builds this phase by phase (P1 to P6). Approving the plan is the only decision needed to start.
