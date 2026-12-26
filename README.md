# vit-thesis: Vision Transformers for gesture recognition from EMG

- **Goal:** Make my MSc thesis code readable and say clearly what its numbers mean.
- **What I did:** Restructured the code, added tests and traced which data split produced each number.
- **Result:** The thesis reports 0.69 accuracy for the pre-trained ViT against 0.47 for the SVM on ten gestures, not reproduced here.
- **Not included:** A full rerun of the thesis experiments.
- **Finished:** 26 December 2026

My MSc thesis asked whether a Vision Transformer (ViT) can beat a traditional support vector machine (SVM) at reading muscle signals (surface EMG), both for recognising hand gestures and for identifying the person making them. In the thesis experiments the pre-trained ViT scored highest on all five tasks, for example 0.69 against 0.47 accuracy on ten gestures, and a ViT trained from scratch came second. Training and test recordings came from the same people and sessions, so these numbers do not show how well the models work on a new user.

*Vision Transformer for Gesture Recognition from EMG Signals*, MSc Digital Media & Computational Intelligence, Aristotle University of Thessaloniki, 2024.

## Thesis results

**Reported in the thesis, single run, not reproduced by this code.** The metric is accuracy on the public GRABMyo dataset.

| Task | Samples | SVM | ViT pre-trained | ViT from scratch |
|---|---|---|---|---|
| Gesture recognition, 5 gestures, 43 people (`5gest`) | 4515 | 0.6223 | **0.8315** | 0.7583 |
| Gesture recognition, 10 gestures, 43 people (`10gest`) | 9030 | 0.4672 | **0.6900** | 0.6039 |
| Gesture recognition, 10 gestures, 17 people (`17participants`) | 3570 | 0.4039 | **0.6269** | 0.5287 |
| User identification, 5 people (`5part`) | 1785 | 0.4761 | **0.7619** | 0.6078 |
| User identification, 10 people (`10part`) | 3570 | 0.2619 | **0.6171** | 0.4165 |

Source: thesis tables 5.2, 5.3 and 5.4. Table 5.1 also compares the average equal error rate with the GRABMyo paper: 0.033 in the paper, 0.041 in the thesis. The saved notebook shows 0.055 to 0.058 per fold, so the 0.041 cannot be traced to it.

What the thesis concluded:

- The ViT beat the SVM on every task.
- The pre-trained ViT stops improving after about a dozen epochs and tends to overfit.
- The ViT trained from scratch gains more from extra data.
- Identifying people is harder than recognising gestures, and both models generalise poorly there.

### Which split produced these numbers

At least 13 of the 15 numbers come from **random per-file splits**, not from the cross-session split (train on sessions 1 and 2, test on session 3) that the thesis text describes. The evidence is in [`legacy/original_notebooks/`](legacy/original_notebooks/), which is unchanged since the first commit (`ed99fd9`):

- All 15 SVM and ViT notebooks pool the files of all sessions and call `train_test_split(..., random_state=42)`, with a test share of 0.33 for the SVM and 0.2 for the ViT. None of them splits by session.
- The accuracies saved in the notebooks match 13 of the 15 table values, allowing for rounding in the last digit. The two exceptions are the `5gest` SVM (0.6008 saved, 0.6223 in the table) and the `10gest` ViT from scratch (0.6029 saved, 0.6039 in the table).
- The saved data sizes fit a random split. The `10gest` SVM trained on 6039 files and tested on 2975, which is exactly a 0.33 share of all 9014 files.

This affects how to read the table:

- **Leakage:** repetitions of the same gesture by the same person in the same session can be in both training and test data, so the accuracies are probably higher than they would be on a new session or a new person.
- **The ViT had an advantage:** each ViT value is the best epoch, chosen on the test files themselves. The SVM result is a single fit.
- **The SVM baseline was weak:** in the four SVM notebooks that match the table, a linear SVM was fitted on the raw flattened signal. PCA was computed but its output was not used, and the signal was not standardised.

The size of these effects has not been measured.

## What this repository is

A tested reimplementation of the thesis experiments as a Python package, `emg_gesture`, with one command-line tool. It replaces the notebooks and fixes the problems above:

- **Splits** keep participants apart by default; cross-session and random splits are options, and every run records which one it used.
- **The test set is scored once.** The best epoch is chosen on separate validation data.
- **Baselines** include an SVM with standardisation, PCA and optional grid search, and LDA, random forest or SVM on standard EMG features.
- **Runs** are seeded, can be repeated over several seeds with mean and standard deviation, and can resume after a crash.

This repository has produced no accuracy results of its own yet. Its tests use synthetic data.

## How to run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,torch]"
python -m pytest -q -rs        # synthetic data, no download
```

To train on the real data, download GRABMyo (see [Data](#data)), then convert it and build the task folders. The `--channels` list drops the four unused channels:

```bash
pip install -e ".[convert]"
python scripts/convert_dat_to_mat.py --source-dir RAW --dest-dir SRC --flatten \
  --channels 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17,18,19,20,21,22,25,26,27,28,29,30
python scripts/prepare_folders.py --source-dir SRC --dest-dir DATA --task all
```

Then train any model on any task:

```bash
emg-gesture svm         --task 10gest --seeds 1,2,3 --set data_dir=DATA/s1_s2_s3_matfiles_10gest
emg-gesture vit-google  --task 10gest --seeds 1,2,3 --set data_dir=DATA/s1_s2_s3_matfiles_10gest
emg-gesture vit-scratch --task 10gest --seeds 1,2,3 --set data_dir=DATA/s1_s2_s3_matfiles_10gest
```

Each run writes its config, metrics, per-class scores and confusion matrix to `runs/`.

- All options, configs, outputs and training controls: [docs/REFERENCE.md](docs/REFERENCE.md)
- Training on a GPU PC, with measured batch sizes: [docs/runbooks/training-on-new-pc.md](docs/runbooks/training-on-new-pc.md)
- What is still to be verified, and how: [docs/verification-plan.md](docs/verification-plan.md)

## Repository layout

```
src/emg_gesture/      the package: data loading, splits, SVM, features, ViT training, evaluation, CLI
configs/              YAML configs: base.yaml < svm.yaml / vit_google.yaml / vit_scratch.yaml < task/<task>.yaml
scripts/              GRABMyo conversion, channel inspection, per-task dataset folders
tests/                pytest suite; CI runs it with and without torch
03_experiments/       notebooks for the PCA search, MLflow plots and the max-samples experiment
legacy/               the original thesis notebooks with their saved outputs; not built or tested
thesis-era-pins.txt   pinned dependencies from the thesis period; not verified
```

## Method

| | Described in the thesis | Found in the notebooks | This package |
|---|---|---|---|
| SVM | PCA(100), rbf kernel, grid search; best `C=1`, `gamma=scale` | Linear kernel on raw signal for four tasks; PCA and rbf for `5gest` | Standardisation, PCA(100), SVC; optional grid search |
| ViT input | 224x224 image from averaged channel amplitudes | Signal flattened and cut to 3x224x224 values | Signal decimated by 2, flattened, padded to 3x224x224 |
| Pre-trained ViT | Google checkpoint, 50 epochs | `google/vit-base-patch16-224-in21k`, 50 epochs | Same checkpoint, pinned revision |
| ViT from scratch | Hidden size 128, 4 heads, 4 layers, 500 epochs | Same sizes, patch size 8; saved runs of 50 to 500 epochs | See [`configs/vit_scratch.yaml`](configs/vit_scratch.yaml) |
| Batch size | 32 | 32 pre-trained; 128 or 256 from scratch | 64 pre-trained, 128 from scratch |

Both ViTs were trained with AdamW, cross-entropy and a learning rate of 1e-4. The thesis hardware was an Intel i9-10900X with two RTX 3090 cards and 64 GB of RAM.

## Data

GRABMyo has 43 participants recorded in 3 sessions, with 16 gestures plus rest and 7 repetitions of each per session. Every recording is 5 seconds at 2048 Hz on 32 channels, of which 28 are used. There are 15351 recordings in total.

- Source: https://physionet.org/content/grabmyo/, about 9.4 GB for version 1.1.0. It is not included in this repository.
- Download without an account: `aws s3 sync --no-sign-request s3://physionet-open/grabmyo/1.1.0/ RAW`
- Licence: Creative Commons Attribution 4.0 according to the dataset listing. Check the dataset page before redistributing anything.

## Limits

- **No new results.** The thesis numbers were not reproduced, and the package has not been fully trained on the real data. So far it has only been used there to pick the channels and to measure batch sizes over two epochs.
- **Not comparable with the thesis.** Splits, preprocessing, SVM and batch sizes differ, so new numbers will differ too.
- **Identification tasks cannot separate participants.** `5part` and `10part` always use a random split, so their accuracy can be inflated.
- **Smaller identification folders.** `scripts/prepare_folders.py` builds `5part` and `10part` from session 3 only, while the thesis used about three times as many files, from all sessions.
- **The ViT input is a workaround.** Reshaping a signal into an image mixes time and channels. A spectrogram input exists but has not been tried on real data.
- **The thesis-era dependency set is untested.** Tests run on newer library versions.

Code-level limits are listed in [docs/REFERENCE.md](docs/REFERENCE.md#code-level-limitations). The thesis itself names small subsets, high dimensionality and memory cost as limits.

## Citation

```
Papadopoulos, G. (2024). Vision Transformer for Gesture Recognition from EMG Signals.
MSc thesis, Aristotle University of Thessaloniki, School of Informatics,
MSc Digital Media - Computational Intelligence.

Pradhan, A., Jiang, N., He, J. (2022). Gesture Recognition and Biometrics ElectroMyogram
(GRABMyo) Dataset. IEEE Dataport.

Pradhan, A., He, J., Jiang, N. (2022). Multi-day dataset of forearm and wrist
electromyogram for hand gesture recognition and biometrics. Scientific Data 9, 733.

Dosovitskiy, A., et al. (2020). An Image is Worth 16x16 Words: Transformers for Image
Recognition at Scale. arXiv:2010.11929.
```

## License

MIT, see [LICENSE](LICENSE).

## Finished

Finished on 26 December 2026. No further work is planned.
Known limits: see [Limits](#limits).
