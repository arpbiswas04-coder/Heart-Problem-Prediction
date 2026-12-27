# Heartlab

**Classifying ECG beats and segmenting the left atrium with PyTorch and MONAI**

Heartlab brings two cardiac imaging and signal-processing experiments into five Jupyter notebooks and an offline dashboard. The ECG experiment asks whether a second classifier can recover missed supraventricular beats while preserving performance on the other classes. The MRI experiment measures how closely a 3D U-Net can trace the left atrium.

**[Open the live dashboard ↗](https://arpbiswas04-coder.github.io/Heart-Problem-Prediction/)** · [Exploring ECGs](part1_ecg/notebooks/01_explore_data.ipynb) · [Improving recall](part1_ecg/notebooks/04_improving_recall.ipynb) · [Segmenting MRI scans](part2_mri/notebooks/01_segmenting_the_left_atrium.ipynb) · [Running locally](#running-locally)

[![Heartlab dashboard showing the refined ECG model and a supraventricular waveform](docs/dashboard.png)](https://arpbiswas04-coder.github.io/Heart-Problem-Prediction/)

> **Educational use only.** These experiments have no clinical validation. The two datasets are independent and do not represent paired observations from the same patients.

## Exploring the dashboard

[Explore Heartlab on GitHub Pages](https://arpbiswas04-coder.github.io/Heart-Problem-Prediction/) or use it offline. For offline access, download or clone the repository, then open [results/index.html](results/index.html) in a browser. Keep the results folder together. The dashboard works offline without Python or a server.

- **ECG analysis** — Switch between CNN v2 and the refined model. Select a true class and an outcome to inspect individual waveforms. Each model uses its own sample of up to 20 beats per class and outcome.
- **Cardiac MRI** — Compare the scan, expert outline and model heatmap. Inspect validation Dice for each volume and across epochs.

To explore a common failure, choose **S · Supraventricular** and **Incorrect**. The displayed score describes the model’s decision. A high score can still accompany a mistake.

## Comparing ECG models

The supplied test split contains **21,892 beats**, including 556 supraventricular beats. The refined model correctly identified **468 of 556**, up from 362. Normal beats incorrectly labeled S fell from 122 to 82.

| Test metric | CNN v2 | Refined model |
| --- | ---: | ---: |
| Accuracy | 97.19% | **97.85%** |
| Macro F1 | 0.855 | **0.885** |
| Supraventricular precision | 73.88% | **83.87%** |
| Supraventricular recall | 65.11% | **84.17%** |
| Normal recall | 98.39% | **98.61%** |
| Ventricular recall | 94.75% | 94.75% |
| Fusion recall | 87.65% | 87.65% |
| Unknown recall | 97.89% | 97.89% |

### Refining the N/S decision

The first CNN uses three convolutional blocks with 32, 64 and 128 filters. It processes 187 samples per beat and predicts one of five classes. Three additional CNNs with kernel widths of 3, 5 and 7 reconsider only normal and supraventricular predictions. They retain 11 positions along the waveform before classification.

The ensemble averages class scores and computes `S / (N + S)`. A validation search selected **0.235** as the decision threshold. The search limited normal-to-S errors to 65% of their initial validation count and required precision to hold for every class. Ventricular, fusion and unknown predictions stayed fixed by design.

[Original metrics](results/ecg/metrics.json) · [Refined metrics](results/ecg_ns/metrics.json) · [Validation policy](part1_ecg/models/ns/policy.json) · [Confusion matrix](results/ecg_ns/evaluation.png)

**Interpreting the results.** The split may contain beats from the same patients in training and testing. The test results also informed the direction of the follow-up experiment. Estimating performance on new patients requires an independent patient-level split. Fusion precision remains low at 54.83%.

## Segmenting the left atrium

The MRI notebook trains a MONAI 3D U-Net directly on Task02 Heart. It used 16 labeled volumes and used four for checkpoint selection. The best checkpoint reached **0.7452 mean validation Dice at epoch 57** of 100. Each volume was resized to 96 × 96 × 64 voxels.

![MRI slice alongside the cyan expert outline and the U-Net prediction heatmap](results/mri/overlay.png)

The reference mask determines the displayed slice. The heatmap shows scores above 0.15. Dice measures overlap across the full resized volume at a threshold of 0.5. The four validation volumes also determined the best epoch, so this score is a model-selection estimate.

[Per-volume metrics](results/mri/metrics.json) · [Training history](results/mri/history.json)

## Running locally

### Setting up Python

The saved runs used Python 3.11 on Windows with CUDA-enabled PyTorch. From the repository root in PowerShell, create a fresh environment using a Python 3.11 interpreter.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
~~~

Select the project environment as the notebook kernel. The pinned requirements use the CUDA 12.8 build of PyTorch. For a CPU-only setup, replace the torch pin with the matching CPU build and remove the CUDA index line before installing. The notebooks select the CPU when CUDA is unavailable.

### Preparing the datasets

Raw files are excluded from Git. Only download the dataset for the experiment you plan to run.

| Experiment | Source | Files to extract |
| --- | --- | --- |
| ECG | [ECG Heartbeat Categorization Dataset on Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) | `mitbih_train.csv` and `mitbih_test.csv` into `data/ecg/raw/` |
| MRI | [Medical Segmentation Decathlon](https://medicaldecathlon.com/) · [Task02 Heart archive](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar) | Matching `la_*.nii.gz` files in `data/Task02_Heart/imagesTr/` and `data/Task02_Heart/labelsTr/` |

The ECG notebooks use the preprocessed MIT-BIH files. The original recordings are available from [PhysioNet](https://physionet.org/content/mitdb/1.0.0/). Refer to the dataset providers for attribution and redistribution terms.

### Working through the notebooks

| Notebook | What to look for |
| --- | --- |
| [01 · Exploring ECG data](part1_ecg/notebooks/01_explore_data.ipynb) | Class imbalance, waveform variation and trailing zeros |
| [02 · Building the CNN](part1_ecg/notebooks/02_build_cnn.ipynb) | Two weighting strategies and their validation histories |
| [03 · Evaluating the CNN](part1_ecg/notebooks/03_evaluating_my_cnn.ipynb) | Per-class errors and a montage of isolated beats |
| [04 · Improving S recall](part1_ecg/notebooks/04_improving_recall.ipynb) | Ensemble training, threshold selection and regression checks |
| [01 · Segmenting the left atrium](part2_mri/notebooks/01_segmenting_the_left_atrium.ipynb) | Volume preparation, training, Dice and overlays |

Six small checkpoints are included under the two `models/` directories. Run the notebooks from the top with `retrain = False` where available. To train from scratch, set it to `True` in the relevant notebook. ECG notebook 02 writes separate checkpoints under `part1_ecg/models/runs/`. ECG notebook 04 and the MRI notebook keep new weights in memory. New runs can produce different scores.

### Rebuilding the dashboard

Edit [the HTML template](tools/dashboard.html), then run the builder from the project root.

~~~powershell
.\.venv\Scripts\python.exe tools/build_dashboard.py
~~~

The builder reads saved metrics and reuses the waveform examples embedded in the checked-in page. With the test CSV and both local prediction exports (`results/ecg/predictions.csv` and `results/ecg_ns/predictions.csv`), it resamples the examples. The page contains selected normalized waveforms and test row numbers. The full prediction files stay local. Running a notebook alone does not update the dashboard.

GitHub Pages automatically publishes changes to the saved dashboard and its five images on `main` through the [deployment workflow](.github/workflows/pages.yml).
