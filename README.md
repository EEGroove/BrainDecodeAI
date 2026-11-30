# BrainDecode AI

BrainDecode AI is a local EEG workbench for brain–computer interface experiments. The web app compares EEGNet and CSP + LDA on left- and right-hand motor imagery, with a Qwen3 assistant that plans experiments from written requests.

![BrainDecode AI homepage showing the public EEG dataset, trial counts, and a raw waveform](docs/images/homepage.png)

*The data workspace with the BCI Competition IV 2a example loaded.*

## Quick start on Windows

1. Install Python 3.13 on Windows x64 and download or clone this repository.
2. Open the project folder and double-click `Start-BrainDecode-LLM.cmd`. On the first run the launcher checks Python dependencies and downloads a pinned llama.cpp CPU runtime and approximately 2.50 GB of Qwen3 weights. It verifies the downloads with SHA-256, then opens the local page in your browser.
3. Load the public example in **Data Management**, then open **Experiment Assistant**. Fill in an example task or write one in the task box and click **Plan and Run**.

The interface is in Chinese. The control names in this README are English translations. Public example files are cached after their first download. Keep the launcher window open during a session and export any results you want to save before closing it. The launcher `Start-BrainDecode.cmd` opens the manual and preset workflows.

The default experiment directory is `D:/ChatGPT/bci-course-practice`. Qwen weights are stored under `D:/ModelCache/huggingface/gguf`. To use another non-C drive, pass the experiment directory as the first argument.

```powershell
.\Start-BrainDecode-LLM.cmd E:\BrainDecode
```

An existing environment can start the app directly from the repository root.

```powershell
$root = 'D:\ChatGPT\bci-course-practice'
& "$root\repro-venv\Scripts\python.exe" -m bci_tool.web --root $root --port 0 --open --local-llm
```

To connect an existing local llama.cpp service, use `--llm-url http://127.0.0.1:8080 --llm-model <model-alias>` in place of `--local-llm`. The local service needs `/v1/chat/completions` with JSON Schema constrained output. Both services listen on loopback. Uploaded waveforms and fitted web classifiers stay in memory for the current session. The pinned runtime and weights are linked below. [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [Quantized GGUF](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/76dc22206b646ece7c569161a42fdd4ae1bdbfcc/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) · [llama.cpp runtime](https://github.com/ggml-org/llama.cpp/releases/tag/b10896)

## Web workflow

| Page | What you can do |
| --- | --- |
| Data Management | Load the public example or import local EEG. Inspect channels, sample rate, label counts, and raw waveforms. |
| Experiment Assistant | Submit a written task to plan validation, tune parameters, compare models, inspect a misclassified trial, and download evidence. |
| Signal Processing | Set the start of a two-second window and its bandpass, optionally standardize each trial, and compare it with the raw signal. |
| AI Decoding | Fit EEGNet and CSP + LDA on the same split. Choose a held-out trial to inspect the predicted class and model score. |
| Model Evaluation | Review accuracy, balanced accuracy, macro F1, inference time, confusion matrices, and trial-level predictions. |
| Experiment Report | Export an offline HTML report, CSV metrics and predictions, and JSON run configuration. |

The public example has 411 left- or right-hand trials from subjects S01–S03 in BCI Competition IV 2a, with 22 EEG channels at 250 Hz. A cached example loads automatically. The manual decoding page initially holds out S03.

### EEG input formats

| Format | Requirements |
| --- | --- |
| BCI IV 2a `.mat` | BNCI `AxxT.mat` files, or `AxxE.mat` files with ground-truth labels. The app keeps the first 22 EEG channels and the left- and right-hand trials without artifact flags. It loads four seconds after the cue before windowing. |
| Epoched `.npz` | Real-valued `eeg` with shape `[trials, channels, samples]`, integer `fs` from 64 to 1024 Hz, and one `labels` entry per trial. Use 0 for left hand and 1 for right hand, or `left_hand` and `right_hand`. Optional fields are `channels`, `subjects`, and `blocks`. |

The upload limit is 64 MB per file, with up to 128 MB of uncompressed NPZ data. NPZ inputs support 10 to 4,000 trials and 2 to 64 channels. Trials within one file must have the same duration, at least two seconds of samples, and at least five trials per class.

### Task planning and validation

The assistant offers a joint search example, a frequency-only example, and a quick epoch-only example. Selecting a button fills the editable task box. **Plan and Run** starts the experiment. The local Qwen3 model receives the task and six summary fields covering trial count, subject count, channels, sample rate, the available split strategy, and the number of eligible holdouts. The Python backend handles the EEG arrays.

Qwen3 returns `tool`, `goal`, `focus`, and `reason`. The backend checks the fields and allowed values. The `run_nested_validation` action starts an experiment. The `clarify_task` action asks the user to refine the request. The `grouped` goal takes up to the first six eligible holdouts sorted by name. The `quick` goal uses the last eligible holdout.

| Outer split | When the backend uses it | What it measures |
| --- | --- | --- |
| Subject holdout | Multiple subjects are available. An eligible split has both classes on each side. | Performance on a held-out subject in the current dataset. |
| Recording-block holdout | One subject has multiple blocks. An eligible split has both classes on each side. | Performance on a separate block from the same subject. |
| Stratified trial holdout | Subject and block metadata cannot distinguish separate groups. About 20% of trials are held out by label. | A check that the workflow runs on the current data. |

If grouping metadata provides no eligible holdout, the experiment stops. The backend checks for overlapping groups and trial indices before each fold and confirms that prediction records match the planned test indices.

### Preprocessing, search, and evaluation

1. **Window and filter.** The app takes a two-second window starting at 0.5 seconds when the trial length permits. For the public example, this means 500 samples per channel relative to the cue. It applies a forward-backward Butterworth bandpass and removes each channel's temporal mean within the trial. The agent leaves per-trial standardization off. Each EEGNet fit estimates its channel scaling from the corresponding training data.
2. **Tune on inner folds.** The search uses the outer training trials only. It uses up to two subject or block holdouts when eligible. It can otherwise use two stratified inner folds if both classes have at least two trials. Joint search compares four combinations of 8–30 Hz or 8–16 Hz with 4 or 8 training epochs. Frequency-only search fixes 8 epochs. Epoch-only search fixes 8–30 Hz. The highest mean inner balanced accuracy wins, with ties resolved by fewer epochs, then candidate order.
3. **Evaluate the held-out group.** EEGNet is refitted on the complete outer training group with the selected configuration. CSP + LDA uses a fixed 8–30 Hz band and the same test trials. Balanced accuracy is the mean of the two class recalls. The app suggests reviewing a model when at least two grouped folds are available, the gap between fold means is at least two percentage points, and the model leads in at least two thirds of the folds.
4. **Inspect and export.** The app identifies errors by comparing model predictions and source labels. For example, trial 4 from S02, run 1, is labeled left hand. EEGNet predicts left hand and CSP + LDA predicts right hand. Select **View Raw Waveform** to inspect that trial. The evidence ZIP includes the plan, candidates, metrics, predictions, execution trace, and offline report.

### Reproduce the web results

The [three-subject run](verified/llm-demo) contains 411 distinct outer test trials. Each fold evaluates four candidate configurations across two inner splits. The mean balanced accuracy across the three held-out subjects is **52.9% for tuned EEGNet** and **76.1% for CSP + LDA**. The intersection of inner trial indices and outer test indices is empty in each fold.

| File | What it records |
| --- | --- |
| `llm_plan.json` | Task text, data summary, tool selection, and rationale. |
| `agent_run.json` | Run configuration, inner train and validation indices, and fold confusion matrices. |
| `tuning_candidates.csv` | Candidate scores and the selection for each fold. |
| `fold_metrics.csv` and `predictions.csv` | Fold metrics and individual outer test predictions. |
| `trace.csv` and `agent_report.html` | Execution order and an offline summary. |

The [validation audit](verified/validation-audit.json) checks subject holdout, recording-block holdout, stratified trial holdout, and two requests that require clarification. The [browser check](verified/example-tasks-audit.json) exercises both alternate examples and a hand-written one-fold joint search on the 411-trial example. All three experiments produced downloadable evidence. A real-time emotion recognition request prompted clarification.

After caching the model and public example through the launcher, run the audit from the repository root. It checks outer group membership, nested split indices, candidate rankings, and predictions.

```powershell
$root = 'D:\ChatGPT\bci-course-practice'
& "$root\repro-venv\Scripts\python.exe" -m bci_tool.validation_audit --root $root --output validation-audit.json
```

## Command-line tools

The CLI runs offline EEG experiments on motor imagery and steady-state visually evoked potentials (SSVEP). It supports dataset download, leave-one-subject-out evaluation, trial export, checkpoint inference, and small end-to-end demos. Each paradigm defines its own input format and reference method.

- **Motor imagery** uses the T session from BCI Competition IV 2a, with left- and right-hand trials from the first 22 EEG channels. It uses a two-second window starting 0.5 seconds after the cue and an 8–30 Hz bandpass. Trial selection uses the source labels and artifact flags.
- **SSVEP** uses Nakanishi2015, with ten subjects, eight occipital channels, and twelve stimulus frequencies. It reads the author's filtered data and uses a two-second window aligned to the source time markers and visual latency from the study. The loader preserves the source label order.

### Install and test the CLI

The recorded environment used Windows and Python 3.13.13 with CPU PyTorch 2.11.0, NumPy 2.5.1, SciPy 1.18.0, and scikit-learn 1.9.0. Run these commands from the repository root with Python 3.13. The full datasets use approximately 0.54 GB. Allow additional space for the environment, caches, and any saved models.

```powershell
$env:BCI_ROOT = 'D:\ChatGPT\bci-course-practice'
New-Item -ItemType Directory -Force -Path "$env:BCI_ROOT\temp" | Out-Null
$env:PIP_CACHE_DIR = "$env:BCI_ROOT\pip-cache"
$env:TEMP = "$env:BCI_ROOT\temp"
$env:TMP = $env:TEMP
python -m venv "$env:BCI_ROOT\repro-venv"
$BCIPython = "$env:BCI_ROOT\repro-venv\Scripts\python.exe"
& $BCIPython -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
& $BCIPython -m pip install -r requirements.txt
& $BCIPython -m pip check
& $BCIPython -m unittest discover -s tests -v
```

### Run the quick demos

Each demo uses the first two subjects for fitting and the third for testing. The two-epoch run prints the held-out subject, balanced accuracy, and a prediction for a real trial.

```powershell
& $BCIPython -m bci_tool demo --root $env:BCI_ROOT --paradigm mi --run-name demo-mi
& $BCIPython -m bci_tool demo --root $env:BCI_ROOT --paradigm ssvep --run-name demo-ssvep
```

### Reproduce the full evaluations

Each fold holds out one complete subject and refits the model and scaling statistics with the remaining subjects. Use a new run name to keep separate output directories. Add `--holdout 1` to run a single fold. The `--save-model` flag stores checkpoints in the selected experiment directory.

```powershell
& $BCIPython -m bci_tool fetch --root $env:BCI_ROOT --paradigm mi
& $BCIPython -m bci_tool fetch --root $env:BCI_ROOT --paradigm ssvep
& $BCIPython -m bci_tool evaluate --root $env:BCI_ROOT --paradigm mi --run-name mi-review --epochs 12 --save-model
& $BCIPython -m bci_tool evaluate --root $env:BCI_ROOT --paradigm ssvep --run-name ssvep-review --epochs 12 --save-model
```

### Predict a single exported trial

This example exports index 0 for motor imagery subject 1 and predicts it with the checkpoint for that subject's test fold. Compare the output with `subject=1,trial_index=0` in the corresponding predictions CSV.

```powershell
& $BCIPython -m bci_tool export-trial --root $env:BCI_ROOT --paradigm mi --subject 1 --index 0
& $BCIPython -m bci_tool predict --model "$env:BCI_ROOT\runs\mi-review\eegnet_s01.pt" --input "$env:BCI_ROOT\trials\mi_s01_trial000.npz"
```

For external inputs, use `np.savez` or `np.savez_compressed`. Supply a finite `eeg` array with shape `[channels, samples]` or `[trials, channels, samples]`, a scalar `fs`, a scalar `paradigm`, and an ordered list of `channels`. Match the source signal units and the checkpoint metadata. Motor imagery expects 250 Hz, 22 channels, and 500 samples. SSVEP expects 256 Hz, 8 channels, and 512 samples.

### Full-dataset results

The CLI results below come from the all-subject evaluation with fixed 12-epoch training. EEGNet uses cross-entropy, Adam with a learning rate of 0.001, and batches of up to 64. The motor imagery baseline fits CSP and shrinkage LDA on training trials. The SSVEP baseline uses canonical correlation analysis (CCA) with sinusoidal references through the third harmonic.

| Paradigm | Method | Balanced accuracy across subjects | Macro F1 | Single-trial inference |
| --- | --- | ---: | ---: | ---: |
| Motor imagery, 9 folds | Majority class | 50.00% ± 0.00% | 33.71% | — |
| Motor imagery, 9 folds | CSP + LDA | 72.00% ± 16.02% | 69.76% | 0.117 ms |
| Motor imagery, 9 folds | EEGNet | 66.70% ± 16.10% | 64.72% | 0.597 ms |
| SSVEP, 10 folds | Majority class | 8.33% ± 0.00% | 1.28% | — |
| SSVEP, 10 folds | CCA | 79.72% ± 21.31% | 79.35% | 0.071 ms |
| SSVEP, 10 folds | EEGNet | 63.50% ± 16.99% | 61.45% | 0.368 ms |

Each run writes `fold_metrics.csv`, `predictions.csv`, confusion matrices, and `run.json` with input checksums, settings, software versions, and example errors. Confusion matrix rows represent true labels and columns represent predictions. The timings measure CPU calls after preprocessing, using a warm-up and the median of up to 36 predictions per fold. The [recorded CLI runs](verified) include these two examples where the baseline predicted the true class and EEGNet made a high-scoring error.

- **Motor imagery** subject 9, run 4, source trial 33. The true class is `right_hand` and EEGNet predicted `left_hand` with a softmax score of 0.900. Use `--index 71` to export the trial.
- **SSVEP** subject 5, block 8, source trial 12. The true stimulus is 14.75 Hz and EEGNet predicted 10.75 Hz with a softmax score of 0.608. Use `--index 95` to export the trial.

## Evaluation scope and data sources

The workbench uses offline, event-labeled trials with a known channel order. The scores characterize subject holdout within each dataset. The motor imagery evaluation uses the T sessions. To assess new devices, dates, or stimulus sets, run a separate evaluation with matching channel and label definitions. Softmax scores are relative model outputs. For a real-time latency evaluation, include window acquisition, transfer, and signal processing in addition to inference.

The downloader reuses cached MATLAB files and the run records include SHA-256 checksums. If a run name is already in use, choose a new one. To diagnose an input format mismatch, export a verified trial from the same paradigm and compare its sample rate and channel order.

- [BCI Competition IV 2a description](https://www.bbci.de/competition/iv/desc_2a.pdf) · [BNCI datasets and terms](https://bnci-horizon-2020.eu/database/data-sets)
- [Nakanishi et al. on SSVEP](https://doi.org/10.1371/journal.pone.0140703) · [Original SSVEP data repository](https://github.com/mnakanishi/12JFPM_SSVEP)
- [EEGNet](https://doi.org/10.1088/1741-2552/aace8c) · [Data leakage in EEG studies](https://doi.org/10.3389/fnins.2024.1373515)

The [MIT License](LICENSE) covers this project's code and documentation. Obtain and use the EEG recordings under the terms of their original data providers.
