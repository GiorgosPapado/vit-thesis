# Runbook: training on the RTX 3060 PC (manual steps M1-M7)

Source: `docs/plans/pre-training-fixes.md`. Context and commands in `docs/TRAINING_HANDOVER.md`. The repo is public: never commit raw data, `.mat` files, `runs/`, weights, `manifest.json` or `config.resolved.yaml`. Placeholders: `<RAW>` raw download, `<SRC>` converted flat folder, `<DATA>` task folders, `<TMP>` scratch folder.

Prerequisite (NEEDS-HARDWARE): the setup and the GPU/bf16 check from the handover. Expected `+cu126` torch, capability (8, 6), `resolve_precision("auto")` giving `bf16`. Do not start M4 before this passes.

| Step | Needs | Status |
|---|---|---|
| M1 download | NEEDS-DATA | not done |
| M2 channels | NEEDS-DATA | not done |
| M3 convert + task folders | NEEDS-DATA | not done |
| M4 batch size measurement | NEEDS-HARDWARE, NEEDS-DATA | not done |
| M5 commit batch sizes | developer commit after M4 | not done |
| M6 SVM grid-search smoke | NEEDS-DATA | not done |
| M7 training queue | NEEDS-HARDWARE, NEEDS-DATA | not done |

## M1: download (NEEDS-DATA)

```powershell
aws s3 sync --no-sign-request s3://physionet-open/grabmyo/1.1.0/ <RAW>
```

Check: the folder size is about 9.4 GB and the records are named like `session1_participant1_gesture1_trial1` (`.hea` + `.dat`).

## M2: channel selection (NEEDS-DATA)

1. `python scripts/convert_dat_to_mat.py --source-dir <RAW> --dest-dir <TMP> --flatten --dry-run` lists the records; there must be no base-name collision.
2. Convert one record into a scratch dir and read its `manifest.json`: `fs` 2048, shape (10240, 32), `sig_name`.
3. `python scripts/inspect_channels.py --source-dir <RAW> --n-records 20` (JSON on stdout).
4. Choose the 4 inactive channels by name and near-zero std. Record the 28 kept indices and the 4 dropped names in the "Selected channels" table of the handover (a developer commits it).

## M3: convert everything and link the task folders (NEEDS-DATA)

```powershell
python scripts/convert_dat_to_mat.py --source-dir <RAW> --dest-dir <SRC> --flatten --channels <28 indices> --source-version 1.1.0
python scripts/prepare_folders.py --source-dir <SRC> --dest-dir <DATA> --task all --link
emg-gesture svm --task 5gest --set data_dir=<DATA>/<5gest folder>
```

The last command confirms `expected_channels: 28` on real data. `<SRC>` and `<DATA>` must be on the same volume for `--link`. Do not re-convert into `<SRC>` after linking (see the warning in the handover).

## M4: batch size measurement (NEEDS-HARDWARE, NEEDS-DATA)

On `5gest`, one seed, 2-3 epochs each:

```powershell
emg-gesture vit-google  --task 5gest --seed 1 --set data_dir=<DATA>/<5gest folder> --set train.epochs=3 --set train.batch_size=32
emg-gesture vit-scratch --task 5gest --seed 1 --set data_dir=<DATA>/<5gest folder> --set train.epochs=3 --set train.batch_size=128
```

Read `peak_reserved_mb` and `epoch_time_s` in `history.csv` (not `peak_mem_mb`, which excludes cached blocks). Optionally repeat with `train.num_workers` 0 and 4. Choose batch sizes with about 15 % VRAM headroom. Confirm `metrics.json` has `precision: bf16`.

## M5: commit the batch sizes (developer)

Set the measured `train.batch_size` in `configs/vit_google.yaml` and `configs/vit_scratch.yaml` and update the batch-size pin in `tests/test_train_vit.py`. List old and new values in the commit message.

## M6: SVM smoke test (NEEDS-DATA)

```powershell
emg-gesture svm --task 5gest --set data_dir=<DATA>/<5gest folder> --set svm.grid_search=true --set "svm.grid.kernel=[rbf]"
emg-gesture svm --task 5gest --set data_dir=<DATA>/<5gest folder> --set svm.kernel=linear --set svm.C=1
```

The first is the rbf grid search (main baseline), the second the linear C=1 reference. Both end with a `metrics.json`; the grid run records `best_params`.

## M7: training queue (NEEDS-HARDWARE, NEEDS-DATA)

By task, in this order: SVM, vit-google, vit-scratch, each with `--seeds 1,2,3`. Grouped is the primary split. Additionally run `--split session --set val_sessions=[2]` for `10gest` and `5gest`. Keep `train.early_stopping.patience` null. Resume a crash with `emg-gesture <same command> --task <T> --resume runs/<dir>` (only `--set data_dir=<path>` is accepted with it). A resumed seeds run writes no `aggregate.json`: compute it from the per-seed `metrics.json` files. Back up `best_model.pth` outside git.
