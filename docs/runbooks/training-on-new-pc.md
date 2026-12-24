# Runbook: training on a GPU PC

How to train the models on the real GRABMyo data, with the settings measured so far. The target is Windows, Python 3.12 and one NVIDIA RTX 3060 (12 GB); the SVM needs only a CPU. All options are described in the [reference](../REFERENCE.md).

Placeholders: `<RAW>` raw download, `<SRC>` converted flat folder, `<DATA>` task folders, `<TMP>` scratch folder.

Never commit raw data, `.mat` files, `runs/`, weights, `manifest.json` or `config.resolved.yaml` (it holds the local data path).

| Step | Status |
|---|---|
| 1. Set up and check the GPU | done |
| 2. Choose the channels | done, 2026-12-13 |
| 3. Convert and build the task folders | `5gest` was used for step 4; no record of the other folders |
| 4. Measure batch sizes | done, 2026-12-13 |
| 5. SVM grid-search smoke test | not done |
| 6. Full training | not done |

## 1. Set up and check the GPU

```powershell
git clone https://github.com/GiorgosPapado/vit-thesis.git; cd vit-thesis
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev,torch,tracking,convert]"
python -m pytest -q -rs
python -c "import torch; from emg_gesture.vit_model import resolve_device; from emg_gesture.train_vit import resolve_precision; d=resolve_device('cuda'); print(torch.__version__, torch.cuda.get_device_capability(0), d, resolve_precision('auto', d))"
```

Expected: a `+cu126` build, capability `(8, 6)`, device `cuda:0` and precision `bf16`.

## 2. Choose the channels

GRABMyo 1.1.0 is about 9.4 GB raw. Download only the versioned folder, because the unversioned one also holds older releases:

```powershell
aws s3 sync --no-sign-request s3://physionet-open/grabmyo/1.1.0/ <RAW>
python scripts/inspect_channels.py --source-dir <RAW> --n-records 20
```

Selected channels:

| Item | Value |
|---|---|
| Kept channel indices (28) | 0-15 (F1-F16), 17-22 and 25-30 (W1-W12) |
| Dropped channels (4) | 16 U1, 23 U2, 24 U3, 31 U4 |
| Records inspected | 20 of 15,351 (evenly spaced), 2026-12-13, GRABMyo 1.1.0 |
| Evidence | U1-U4 have a standard deviation of about 0.006 mV; kept channels 0.03-0.10 mV (median about 0.058). The inspector's 1 % relative threshold did not flag them, so the choice rests on the names and this gap. |

The inspector pools samples, so it does not report per-record standard deviation or NaN counts. The converter warns about each record with NaNs.

## 3. Convert and build the task folders

Converted to float32 with 28 channels, the data takes about 20 GB. The task folders need the same again unless they are hardlinked with `--link`.

```powershell
$ch = "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17,18,19,20,21,22,25,26,27,28,29,30"
python scripts/convert_dat_to_mat.py --source-dir <RAW> --dest-dir <TMP> --flatten --dry-run
python scripts/convert_dat_to_mat.py --source-dir <RAW> --dest-dir <SRC> --flatten --channels $ch --source-version 1.1.0
python scripts/prepare_folders.py --source-dir <SRC> --dest-dir <DATA> --task all --link
```

- The dry run must show no base-name collisions.
- `<SRC>/manifest.json` should show `fs` 2048 and the four dropped channels.
- **After `--link`, `<SRC>` and the task folders share the same files.** Treat them as read-only. Converting into `<SRC>` again breaks the links and leaves the task folders on the old data; if in doubt, delete `<DATA>` and rebuild it.

## 4. Batch sizes

Measured on 2026-12-13 on an RTX 3060 12 GB with `5gest`, seed 1, 2 epochs and bf16:

| Model | Batch | `epoch_time_s` | `peak_reserved_mb` | Verdict |
|---|---|---|---|---|
| vit-google | 64 | about 61 | 6,712 | used |
| vit-google | 128 | about 60 | 11,480 | no time gain, almost no headroom |
| vit-scratch | 128 | about 31 | 7,584 | used |
| vit-scratch | 256 | about 40 | 15,056 | exceeds 12 GB and is slower |

The configs hold the chosen sizes, and `tests/test_train_vit.py` pins them. At 31 s per epoch, 500 epochs of `vit-scratch` take about 4.3 h per run on `5gest`, and about twice that on `10gest`. The accuracies of these two-epoch runs mean nothing.

To measure another GPU, run two or three epochs with `--set train.batch_size=N` and read `peak_reserved_mb` in `history.csv`. Leave about 15 % of the memory free. The batch size changes the learning-rate schedule, so record it with the results.

## 5. SVM smoke test

```powershell
emg-gesture svm --task 5gest --set data_dir=<DATA>/s1_s2_s3_matfiles_5gest --set svm.grid_search=true --set "svm.grid.kernel=[rbf]"
emg-gesture svm --task 5gest --set data_dir=<DATA>/s1_s2_s3_matfiles_5gest --set svm.kernel=linear --set svm.C=1
```

The first is the rbf grid search described in the thesis and the main baseline. The second is a cheap linear reference.

## 6. Full training

For each task, run `svm`, `vit-google` and `vit-scratch` with `--seeds 1,2,3`. Choose the split on purpose and report it:

- **Default (`grouped`):** participants are kept apart. This is the main result, because it measures performance on new users.
- **`--split session --set val_sessions=[2]`:** trains on session 1, validates on session 2 and tests on session 3. Only for the gesture tasks, and `val_sessions` applies only to the ViT.
- **`--split random`:** optimistic, because the same people and sessions are on both sides. This is the kind of split the thesis notebooks used.

Keep `train.early_stopping.patience` null. Continue a crashed run with `emg-gesture <same command> --task <T> --resume runs/<dir>`; only `--set data_dir=<path>` can be added. A resumed `--seeds` run writes no `aggregate.json`, so compute the mean and standard deviation from the per-seed `metrics.json` files.

Back up `best_model.pth` outside git.

## Design choices behind the defaults

| Choice | Reason |
|---|---|
| Decimate the ViT input by 2 | 28 x 5120 = 143,360 values fit in the 150,528 the ViT takes, so it sees the whole 5 s window like the SVM |
| Keep participants apart by default | It is the honest measure for new users |
| Hold out a whole session for validation in session mode | A random validation split puts repetitions of the same recording on both sides |
| Store float32 | Half the disk space and SVM memory of float64 |
| Same `test_size` (0.2) for every model | All models share the same test files for a given seed |

Known gaps: `metrics.json` does not record which channels or dataset version a run used, and float32 loading has not been compared with float64 on real data.
