# Pre-training fixes: vit-thesis

Written 2026-12-12 from a static review of branch `wip-2026-12-12` (`py_compile` passed; no tests or training run). Line numbers are from that commit; re-check before editing. Work on a new branch off `wip-2026-12-12`. This repo is **public**: no weights, data or local paths in git.

## Context

- Training PC (this one): **RTX 3060 12 GB** (Ampere, compute 8.6, bf16 supported, driver 610.88), 63 GB RAM, Ryzen 7 7700X, ~155 GB free on C:, `core.autocrlf=false`. Single GPU. cu126 wheels are fine for this GPU.
- Data: GRABMyo on PhysioNet, CC BY 4.0, **~9.4 GB raw** (the handover's "~40 GB" is wrong for the download; ~40 GB is roughly the float64 converted size). Download only the versioned folder:
  `aws s3 sync --no-sign-request s3://physionet-open/grabmyo/1.1.0/ C:\data\grabmyo\raw`
  (or the 9.1 GB ZIP from https://physionet.org/content/grabmyo/). Syncing the unversioned root pulls older releases; `--flatten` then stops with "base-name collision" during `--dry-run`, so nothing is double-counted silently.
- Converter facts (static read): `find_records` uses `rglob("*.hea")` with a matching `.dat`; only naming assumption is `session<k>_participant<k>_gesture<k>_trial<k>`; reads `p_signal`, `fs`, `sig_name`; writes `data_emg` as (time, channels). Never run on real files.

## Owner decisions (2026-12-12)

- **Channels: 28** (the other 4 are always inactive).
- Other choices delegated; decided below.

## Decisions made for you

| Topic | Decision | Why |
|---|---|---|
| ViT input vs 150,528 limit | Downsample time by 2 (`scipy.signal.decimate`, anti-aliased) before flattening: 28 x 5120 = 143,360 fits, so the whole 5 s window is seen | Today the ViT sees only the first ~2.6 s (28 ch) while the SVM sees 5 s. Decimation keeps channel identity (spectrogram mode averages channels into 3 groups). 1024 Hz keeps content up to ~512 Hz, which covers most surface-EMG power; state this. |
| SVM baseline | Main: thesis setup, rbf + GridSearchCV (`--set svm.grid_search=true`, untested: test it on 5gest first). Also report the current linear C=1 as a cheap reference | Comparability with the thesis |
| Splits | Primary: `grouped` (participant-disjoint). Secondary: `--split session` for 10gest/5gest only, as the thesis comparison | `grouped` is the honest new-user number |
| Session-mode validation | `--set val_sessions=[2]` for ViT runs | Random per-file val leaks sibling trials and inflates best-epoch selection |
| Converted dtype | float32 | Halves disk (~20 GB instead of ~40 GB) and SVM RAM |

## Fix before training

1. **Same test fraction for every model.** `configs/svm.yaml` inherits `base.yaml: test_size: 0.33`; `vit_google.yaml`/`vit_scratch.yaml` use `0.2` + `val_size: 0.2`. Set `test_size: 0.2` in `base.yaml` (or `svm.yaml`) and add a test that all three configs resolve to the same test participants for a given seed.
2. **Implement the decimation input** in `data.py:load_sample` (new `input_repr` or a `decimate` option, default on for ViT), with a unit test that the flattened length is <= 150,528 and covers the whole window. Keep the old truncation selectable only for reproducing the README numbers.
3. **Pick the 28 channels before converting.** Run `convert_dat_to_mat.py --dry-run`, convert one record, check `manifest.json`: `sig_name`, `fs=2048`, shape (10240, 32). Identify the 4 inactive channels by name and by near-zero variance across a few records; record their indices in a config/doc, then convert all with `--channels`.
4. **Resume and per-epoch history** in `train_vit.py:fit` / `run_vit`: append `history.csv` each epoch, save `last.pth` (model + optimizer + scheduler + epoch + RNG) besides `best_model.pth`, and add `--resume`. 15 scratch runs of 500 epochs are queued; today a crash loses history and metrics.
5. **Mixed precision (bf16 autocast)** and a measured batch size on the 3060. Start `vit_google` batch 32, `vit_scratch` batch 128, measure peak memory and epoch time on one `5gest` seed, then fix the batch sizes in config. The per-step scheduler depends on batch size: record it with the results.

## Should fix

6. `data.py:load_flattened` returns float64 and `cli.py:~140` builds `np.array([...])` (doubles peak). Cast to float32 and preallocate. With 63 GB RAM, 10gest fits once this is done.
7. Early stopping (patience on val accuracy) as an option; keep it off for thesis-reproduction runs.
8. Pin one GPU explicitly: `fit` wraps in `DataParallel` whenever >1 GPU is visible. Add a `device` setting validated at start (fails with a clear error if CUDA is requested but missing).
9. `vit-google` downloads from Hugging Face on first use: pin the model revision in config and document the cache/network need.
10. Disk plan: raw 9.4 GB + float32 converted ~20 GB + task folders. `prepare_folders.py` copies files; consider hardlinks to avoid ~50 GB of copies.
11. Update `docs/TRAINING_HANDOVER.md`: versioned s3 path, real sizes, `--channels` before first conversion, HF network need, decisions above. README: scheduler bullet describes legacy behaviour; `legacy/` and `03_experiments/` still tracked although README says removed.

## Not verified

Real GRABMyo contents and channel names; tests (`features.py`, `augment.py`, `evaluate.py`, `tracking.py`); one hit in `tests/test_tracking.py` for host paths not inspected; RAM/VRAM/time.
