# Training handover: EMG ViT and SVM on another PC

Written 2026-12-12. **State: no trained model checkpoint was found**, and nothing has been re-run on real data since the refactor. The thesis numbers in the README are not reproduced. `README.md` is the full reference; this is the short path.

## Setup (Windows, Python 3.12, NVIDIA GPU)

```powershell
git clone https://github.com/GiorgosPapado/vit-thesis.git; cd vit-thesis; git checkout wip-2026-12-12
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev,torch,tracking,convert]"
python -m pytest -q -rs
```

The SVM baseline needs CPU only.

## Data (public, CC BY 4.0 per the listing; verify on the dataset page)

GRABMyo, about 40 GB on the old PC's figures: `aws s3 sync --no-sign-request s3://physionet-open/grabmyo/ <RAW>` (needs the AWS CLI).

```powershell
python scripts/convert_dat_to_mat.py --source-dir <RAW> --dest-dir <SRC> --flatten --dry-run
python scripts/convert_dat_to_mat.py --source-dir <RAW> --dest-dir <SRC> --flatten
python scripts/prepare_folders.py --source-dir <SRC> --dest-dir <DATA> --task all --dry-run
python scripts/prepare_folders.py --source-dir <SRC> --dest-dir <DATA> --task all
```

The converter has never been run on real GRABMyo files. The thesis used 28 of 32 channels, but the script keeps all unless `--channels` is given: check the channel names in `<SRC>/manifest.json` and choose before converting.

## Train

For each task `10gest 5gest 17participants 10part 5part`:

```powershell
emg-gesture svm         --task 10gest --seeds 1,2,3 --set data_dir=<DATA>/<task folder>
emg-gesture vit-google  --task 10gest --seeds 1,2,3 --set data_dir=<DATA>/<task folder>
emg-gesture vit-scratch --task 10gest --seeds 1,2,3 --set data_dir=<DATA>/<task folder>
```

Choose the split on purpose and report it:
- default (`grouped`): participant-disjoint, the honest measure for new users;
- `--split session`: sessions 1+2 train, 3 test, closest to the thesis (only meaningful for `10gest` and `5gest`);
- `--split random`: optimistic, same participant and session on both sides.

Start with one seed on `5gest` to measure time and memory. Time per run is not measured. The thesis used 2x RTX 3090; on 6 GB, lower `batch_size` if needed. Scratch training is 500 epochs and by far the longest.

## Keep the model

Each run writes `runs/<name>/best_model.pth`, `metrics.json` and the resolved config. Weights never go in git (this repo is **public**): back them up to a drive or private storage and commit only the metrics, after checking them.

Known limit that affects the result: the default `flatten` input keeps only the first 150,528 values of each window, so the ViT sees less of the signal than the SVM (see README, Known limitations).
