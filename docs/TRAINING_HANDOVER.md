# Training handover: EMG ViT and SVM on the RTX 3060 PC

Updated 2026-12-13. Branch `pre-training-fixes` (uncommitted work may still be on it, check `git status`). **State: no trained model exists**, and nothing has been run on real GRABMyo data or on a GPU since the refactor. The thesis numbers in the README are not reproduced. `README.md` is the full reference; the step-by-step manual checklist (M1-M7, each marked NEEDS-HARDWARE or NEEDS-DATA) is `docs/runbooks/training-on-new-pc.md`; this file is the short path.

Target: Windows, Python 3.12, one NVIDIA RTX 3060 (12 GB, sm_86), about 63 GB RAM, CUDA 12.6 torch wheels (`cu126`). The SVM baseline needs CPU only. The repo is **public**: never commit weights, data, `runs/`, `manifest.json` or `config.resolved.yaml` (it holds the local `data_dir`).

## Setup

```powershell
git clone https://github.com/GiorgosPapado/vit-thesis.git; cd vit-thesis; git checkout pre-training-fixes
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev,torch,tracking,convert]"
python -m pytest -q -rs
```

`wfdb` lives in the `convert` extra, which `inspect_channels.py` and `convert_dat_to_mat.py` need; without it their tests skip. Last full run in a torch venv (CPU torch): 289 passed, 3 skipped (the wfdb tests were not run there).

### GPU and bf16 check (NEEDS-HARDWARE)

```powershell
python -c "import torch; from emg_gesture.vit_model import resolve_device; from emg_gesture.train_vit import resolve_precision; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); d=resolve_device('cuda'); print(d, resolve_precision('auto', d), resolve_precision('bf16', d))"
```

Expected: a `+cu126` build, capability `(8, 6)`, device `cuda:0`, and `bf16` for both `auto` and `bf16`. `device: cuda` without a working GPU raises an error naming the fix (there is no silent CPU fallback; `auto` uses `cuda:0` if present, else CPU). Training is single-device: `DataParallel` is gone.

## Data (public, CC BY 4.0 per the listing; verify on the dataset page)

GRABMyo 1.1.0 is about 9.4 GB raw: `aws s3 sync --no-sign-request s3://physionet-open/grabmyo/1.1.0/ <RAW>` (AWS CLI needed). Converted to float32 with 28 channels it is about 20 GB, and the task folders add the same again unless they are hardlinked (`--link`).

### 1. Choose the channels (before the first conversion)

The converter keeps all 32 channels unless `--channels` is given, but the pipeline expects 28 (`expected_channels: 28`, checked on the first file; a mismatch errors with "convert with --channels"). The ViT window holds 143,360 values for 28 channels after decimation by 2; 32 channels would exceed 150,528 and be truncated again.

```powershell
python scripts/convert_dat_to_mat.py --source-dir <RAW> --dest-dir <TMP> --flatten --dry-run
python scripts/inspect_channels.py --source-dir <RAW> --n-records 20
```

`inspect_channels.py` prints JSON on stdout (nothing is written): per channel the index, `sig_name` and std pooled over the records read, plus `near_zero_variance_indices`. Pick the 4 inactive channels by name and near-zero std, then fill this table (a developer commits it; the channel names are not secret):

| Item | Value |
|---|---|
| Kept channel indices (28) | 0-15 (F1-F16), 17-22 and 25-30 (W1-W12) |
| Dropped channels (index, `sig_name`) (4) | 16 U1, 23 U2, 24 U3, 31 U4 |
| Records inspected / date | 20 of 15,351 (evenly spaced), 2026-12-13, GRABMyo 1.1.0 |
| Evidence (std of dropped vs median kept) | U1-U4 std about 0.006 mV each; kept channels 0.03-0.10 mV (median about 0.058). The inspector's 1 % relative threshold did not flag them, so the choice rests on the names and this gap. Matches the thesis's 28 channels. |

Limits of the inspector: it pools samples, so it does not report per-record std or NaN counts; the converter prints a warning per record with NaNs.

### 2. Convert and build the task folders

```powershell
python scripts/convert_dat_to_mat.py --source-dir <RAW> --dest-dir <SRC> --flatten --channels <28 indices> --source-version 1.1.0
python scripts/prepare_folders.py --source-dir <SRC> --dest-dir <DATA> --task all --dry-run
python scripts/prepare_folders.py --source-dir <SRC> --dest-dir <DATA> --task all --link
```

The converter writes float32 and `<SRC>/manifest.json` (fs, units, `sig_name`, channels, `dtype`, `dropped_channels`, `source_version`). `--source-version` is optional (default null) but record it so the manifest says which dataset version it came from. `--link` hardlinks the files into the task folders (same volume only; a cross-volume error tells you to drop `--link`). The default is a copy.

**Warning (hardlinks):** after `--link`, `<SRC>` and the task folders share the same data. Do not re-convert into `<SRC>` or re-run `prepare_folders.py` into a linked folder without understanding what happens: the converter (with `--force`) now unlinks each existing `.mat` before writing it, so a re-conversion breaks the link and leaves the task folders on the OLD data, silently different from `<SRC>`. `prepare_folders.py --force` likewise unlinks before it copies or links. When in doubt, delete `<DATA>` and rebuild it. Treat the files as read-only.

The converter has never been run on real GRABMyo files (only on synthetic records): check the dry-run lists records with no base-name collision, and convert one record into a scratch dir first (`manifest.json`: `fs` 2048, shape (10240, 32), `sig_name`).

## Train

Smoke test first, one seed on `5gest`, 1 epoch, on the GPU (NEEDS-HARDWARE, NEEDS-DATA):

```powershell
emg-gesture svm --task 5gest --set data_dir=<DATA>/<5gest folder>
emg-gesture vit-google --task 5gest --seed 1 --set data_dir=<DATA>/<5gest folder> --set train.epochs=1
```

The SVM run checks `expected_channels` on real data. In the ViT run check `history.csv` (numeric `epoch_time_s`, `peak_mem_mb`, `peak_reserved_mb`) and `metrics.json` (`precision: bf16`, `device_name`, finite loss, `model_revision`). First use downloads the pinned model from Hugging Face (network needed; `HF_HOME` sets the cache; afterwards `HF_HUB_OFFLINE=1` works from the cache; `--resume` needs the same access).

### M4: measure batch sizes (NEEDS-HARDWARE, NEEDS-DATA)

On `5gest`, one seed, 2-3 epochs: the starting points were `vit-google` with `--set train.batch_size=32` and `vit-scratch` with `--set train.batch_size=128`; the sizes measured (64, 128 and 256) and the result are in the M4 results below, and the configs now hold 64 and 128. Read **`peak_reserved_mb`** (what decides an OOM; `peak_mem_mb` is allocated memory only) and `epoch_time_s` from `history.csv`; optionally try `train.num_workers` 0 and 4 (`scipy.signal.decimate` runs per sample per epoch, so measure dataloader throughput). Choose batch sizes with about 15 % VRAM headroom (about 10 GB of 12 GB reserved), then a developer commits them in the configs and updates the pin in `tests/test_train_vit.py`. Batch size changes `steps_per_epoch` and so the LR schedule; it is recorded in `metrics.json`.

### Full queue

For each task `10gest 5gest 17participants 10part 5part`, in this order (SVM, vit-google, vit-scratch):

```powershell
emg-gesture svm         --task 10gest --seeds 1,2,3 --set data_dir=<DATA>/<task folder>
emg-gesture vit-google  --task 10gest --seeds 1,2,3 --set data_dir=<DATA>/<task folder>
emg-gesture vit-scratch --task 10gest --seeds 1,2,3 --set data_dir=<DATA>/<task folder>
```

Choose the split on purpose and report it:
- default (`grouped`): participant-disjoint, primary, the honest measure for new users;
- `--split session --set val_sessions=[2]`: sessions 1+2 train, 3 test, closest to the thesis; secondary, only for `10gest` and `5gest`; `val_sessions=[2]` holds out a whole session for validation (otherwise the validation split is random per file and optimistic);
- `--split random`: optimistic, same participant and session on both sides.

Scratch training is 500 epochs and by far the longest; time per run is not measured. `test_size` is 0.2 for every method now, so all three models share the test files for a seed.

### Resume and early stopping

A crashed ViT run is continued with `emg-gesture vit-google --task 10gest --resume runs/<dir>` (use the same command name as the original run; `--task` must match). It reloads the stored `config.resolved.yaml` and `last.pth`, and accepts no `--set` except `--set data_dir=<path>` (for another PC); `--seed`, `--seeds` and `--split` are rejected. It refuses a finished run (`metrics.json` exists), a changed file split, precision or `model.revision`. A resumed `--seeds` run does not write `aggregate.json` (no aggregate subcommand yet). MLflow opens a new run on resume. Resume is bit-exact only on CPU with `num_workers=0`; on GPU it is statistically equivalent. `last.pth` is about 1 GB for vit-google and is deleted after success unless `train.keep_last_checkpoint: true`.

Early stopping is off by default (`train.early_stopping.patience: null`) and must stay off for thesis-comparison runs; it truncates the cosine schedule.

### M4 results (measured 2026-12-13, RTX 3060 12 GB, `5gest`, seed 1, 2 epochs, bf16)

| Model | batch | epoch_time_s | peak_reserved_mb | Verdict |
|---|---|---|---|---|
| vit-google | 64 | about 61 | 6,712 | use |
| vit-google | 128 | about 60 | 11,480 | no time gain, almost no headroom |
| vit-scratch | 128 | about 31 | 7,584 | use |
| vit-scratch | 256 | about 40 | 15,056 | exceeds 12 GB (spills to system memory on Windows), slower |

A first vit-google run at batch 32, 1 epoch, reserved 4,080 MB and took 96.5 s (includes warm-up; not comparable). Chosen: vit-google 64, vit-scratch 128 (below the 15 % headroom limit of about 10 GB). The configs now hold 64 and 128 and the pin in `tests/test_train_vit.py` matches (they were 32 and 256, never measured). The thesis batch sizes are therefore not reproduced; the batch size is recorded in `metrics.json`. Rough scratch cost at 128: 500 epochs x 31 s is about 4.3 h per run on `5gest`, about twice that on `10gest`, times 3 seeds. Only 2 epochs were measured, so the accuracies (0.70 and 0.53 for google, about 0.2 for scratch) mean nothing.

## Keep the model

Each run writes `runs/<name>/best_model.pth`, `metrics.json` and `config.resolved.yaml`. **Weights never go in git** (this repo is public): back them up to a drive or private storage. Commit only metrics you have checked, and not `config.resolved.yaml` or any `manifest.json`.
