# BrainAI — Neural Link 3D EEG Workspace

- **Maintainer:** Mekala Rama Venkata Charan ([@RamaVenkataCharan](https://github.com/RamaVenkataCharan))
- **Email:** ramavenkatacharan@gmail.com
- **Repository:** [github.com/RamaVenkataCharan/BrainAI](https://github.com/RamaVenkataCharan/BrainAI)
- **License:** Apache License 2.0 (see [LICENSE](LICENSE))

This research prototype builds on the [Brain–AI Hybrid Interface](https://github.com/NandiniTele/Brain-AI-Hybrid-Interface-for-Human-AI-Interaction) project. The current implementation lives in `backend` and `frontend`. The previous reports, weights, experiments, `UPSTREAM_README.md` and `backend/archive` document the earlier version and its different methods. Use the current report below for this build.

## Try it in Windows

1. Clone this repository (`git clone https://github.com/RamaVenkataCharan/BrainAI.git`) or extract the archive if needed. For a no-install preview, open **Neural-Link-3D.html** in Edge or Chrome. The file contains precomputed predictions for the first 12 seconds of each of 15 actual recordings. Choose a recording, pause, compare Raw and Filtered traces, or save the recent history as CSV. It does no live inference.
2. For the complete recordings and new predictions, double-click **Start-BrainAI.cmd**. The launcher checks `.venv` (or an existing workspace environment) and uses `uv` or Python to install the packages on first launch. This may need internet access. Python 3.12 is recommended. Keep the terminal open, then visit [the dashboard](http://127.0.0.1:8000/dashboard/) (if port 8000 is occupied, the launcher automatically selects an available local port and prints the URL). Press Ctrl+C in that terminal to stop.
3. Compare the reference task with the highest-scoring predicted class. Switch recordings to test another participant. Add a simulated blink, muscle noise, mains interference or pink noise. The History tab keeps the latest windows across recording changes for this page session. The offline preview uses clean replay settings and cannot inject artifacts.
4. The info button next to **Integrated Gradients** shows the largest signed Integrated Gradients contributions from the training-fold mean to the selected class logit. Positive values support the score. Negative values reduce it. The integration error measures the gap between summed contributions and the logit change. These are model explanations, with no causal interpretation.
5. **Evaluation** reports non-overlapping test windows. The rolling display advances by 0.25 s per update for a two-second window. Overlapping replay predictions are excluded from evaluation. CSV exports include up to 1,000 recent predictions from the current browser session. The local server also logs predictions to backend/telemetry.db.

### Explore the atlas

- Select a contact, waveform row or contribution bar. The selected channel appears in orange on the atlas, signal monitor and recording timeline. The settings gear lets you choose any of the 19 electrodes.
- Drag to orbit, scroll to zoom, or select a camera angle below the brain. The controls at the top enable automatic orbit, reset, layers and an expanded atlas. Press **R** to reset or **F** to expand. Escape restores the split view.
- Use **Layers** to separate contacts, inspect the surface mesh, switch labels, show the translucent cap or cut through the hemispheres. The cutaway clips a surface mesh and does not show internal scan slices. The dimensional scale is for the reference model.
- **Signal pulse** follows the selected channel amplitude at the white cursor. **Sensor activity** enables optional halos from the filtered, standardized RMS over approximately 125 ms around the cursor. These are scalp channel observations on a shared anatomical template. Electrode locations are approximate and do not localize neural sources.
- Select **Band power** for the full window's quality, relative band shares and illustrative spectral ratios. The mini spectrum shows square-root mean power per bin group for the selected filtered channel. The classifier and attributions use all 19 filtered channels even when viewing raw signals.
- Click or drag the recording rail to seek. The shaded span covers the two-second analysis window. Use the +/- timeline controls to zoom and Space to pause or resume. At the end, playback loops. Offline seeks snap to the nearest available 0.25-second step.
- WebGL displays the anatomical surface and metallic contact stacks. If unavailable, a software renderer projects the same triangles, with simpler lighting, contacts and slower camera movement. Both versions use the operating system's reduced motion preference.

The built-in dashboard runs without Node. This is a single-user local development app with shared replay settings. Keep it on loopback. The upstream authentication defaults are for demonstrations. Change the environment credentials and JWT secret before any shared deployment.

## What was measured

The included task model uses the compact residual CNN, BiLSTM, attention and Transformer architecture. The sequence axis indexes the 27 features per channel. Only the classification output is trained. Legacy regression outputs are unused. Training uses 8 epochs, AdamW, fold-specific scaling and class weighting, and a fixed seed.

| Held-out participant | Training participants | Windows | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| S001 | S002, S003 | 246 | 26.42% | 24.10% |
| S002 | S001, S003 | 243 | 30.04% | 26.98% |
| S003 | S001, S002 | 246 | 28.46% | 30.23% |
| Equal-weight mean | Three folds | 735 total | **28.31%** | **27.10%** |

The small three-person sample and low scores limit generalization. The largest individual class accounts for 185 of 735 windows (25.17%). The model predicts one of five recording conditions assigned by run, including intervening rest segments. This evaluation does not decode individual movement events or establish someone's mental state. Focus, attention, stress and fatigue are illustrative spectral ratios with formulas on the dashboard. Softmax confidence is uncalibrated. Synthetic replay is labelled and excluded from training and scoring.

The current report and all four checkpoints are in [the PhysioNet run](backend/runs/PhysioNet/1db13c0968704aa4b15bc9883fb40c86/report.json). The subject-specific models drive replay for known participants. The all-subject model is reserved for previously unseen participants or explicitly synthetic input. The application only uses checkpoints matching its feature schema. A successful training run switches the current.txt pointer while retaining earlier runs.

## Import licensed emotion datasets

Supply only recordings you have permission to use. Unavailable datasets stay disabled. Keep imported files private and load only trusted official DEAP Python archives.

| Dataset | Expected files under backend/data | Target and native rate |
| --- | --- | --- |
| PhysioNet | mne/**/S001R01.edf and similar names | Runs 1, 4, 6, 2 and 3 map to eyes-open rest, fist imagery, fists/feet imagery, eyes-closed rest and fist movement. 160 Hz |
| DEAP | deap/data_preprocessed_python/s01.dat or deap/data_preprocessed_matlab/s01.mat | 128 Hz. Use one format per participant. The first 32 channels contain EEG. Remove the 384-sample baseline from 8,064 samples. Valence and arousal scores above 5 form the high group, giving four quadrants. |
| SEED | seed/Preprocessed_EEG/1_20131027.mat and label.mat | Original three-class SEED at 200 Hz. Each session contains 15 numbered EEG arrays with 62 channels. Negative, neutral and positive correspond to −1, 0 and 1. All sessions of each participant stay together. |

The source folders can also live under a common alternative root set with EEG_DATA_DIR. Each dataset needs at least two participants and every training fold must contain all its classes. The importers accept the original preprocessed arrays and standard SciPy-readable MAT files. SEED-IV and MATLAB v7.3 HDF5 are outside this build. Format tests exercise both importers with generated temporary files. No DEAP or SEED results have been measured.

### Training and verification

In PowerShell from the project root, after the launcher has prepared the environment, run the appropriate commands. Omit either optional training line if that dataset is absent.

```powershell
$python = if (Test-Path '.\.venv\Scripts\python.exe') { (Resolve-Path '.\.venv\Scripts\python.exe').Path } else { (Resolve-Path '..\work\env\Scripts\python.exe').Path }
Set-Location backend
& $python -m pytest tests -q
& $python verify_results.py
& $python train.py --dataset DEAP --epochs 8
& $python train.py --dataset SEED --epochs 8
```

To retrain the bundled task model, run `train.py --dataset PhysioNet --epochs 8` with that Python interpreter. Run `export_replay.py` after retraining to regenerate the offline file. Restart the backend after CLI training and refresh the dashboard. Checkpoint selection and evaluation remain separate for each dataset.

The shared pipeline selects 19 named electrodes, clips extreme samples with a median-based threshold, applies a 50 Hz notch and 0.5–40 Hz bandpass, and standardizes each channel per window. Features include Welch band power, Hjorth statistics, spectral entropy, time-domain moments and four-level Haar features. All three datasets retain their own sampling rates in training and replay. Flat channels and outlier samples are flagged. The old broad fallback to noise has been removed from the active loaders.

### Frontend and verification

The dashboard, standalone exporter and optional Node build share the frontend in **backend/dashboard**. The frontend directory provides the build, automated checks and optional development redirect. Run "npm run build" from the project directory with Node 20 or later. No frontend package downloads are needed. **backend/export_replay.py** rebuilds the standalone file including the mesh, 19-channel replay, predictions and libraries. The packaged PhysioNet recordings are also used by the local server.

The backend test suite covers signal loading, preprocessing, model isolation, attribution, recording selection, overview data and paused seeks. **backend/verify_results.py** checks the 615 preview frames, compares boundary windows with fresh inference and recomputes all 735 held-out predictions. **frontend/test.cjs** checks the geometry and chart calculations.

## Attribution

The [BrainNet Viewer](https://doi.org/10.1371/journal.pone.0068910) Ch2 template includes the cerebellum. The source surface, conversion code, modification notes, licenses and Three.js notice are in **tools** and **backend/dashboard/vendor**. Run "python tools/build_surface.py" with the project dependencies to rebuild the packed 3D asset. Retain these files when distributing the project.

This includes a subset of Schalk et al., [EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/), PhysioNet, DOI [10.13026/C28G6P](https://doi.org/10.13026/C28G6P). Data and derived replay are provided under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). The replay uses a reduced electrode set, two-second windows, processed signals and model output. Retain this attribution.

Format references include [DEAP preprocessing](https://torcheeg.readthedocs.io/en/latest/_modules/torcheeg/datasets/emotion_recognition/deap.html) and [SJTU SEED](https://bcmi.sjtu.edu.cn/home/seed/seed.html). Original project credit remains with NandiniTele. Maintained at [github.com/RamaVenkataCharan/BrainAI](https://github.com/RamaVenkataCharan/BrainAI) by Mekala Rama Venkata Charan under the terms in [LICENSE](LICENSE) and the third-party dataset and asset notices above.
