# PatientWatch

**A Computer Vision-Based Edge Architecture for Motion-Resilient, Contactless Patient Monitoring**

PatientWatch is an edge-native physiological Early Warning System (EWS) designed for critical care environments (ICUs, NICUs, burn units, and isolation wards). Using a single monocular RGB camera, it extracts multi-modal vital signs—**Heart Rate (HR)**, **Respiratory Rate (RR)**, and **Behavioral Agitation (RASS)**—locally at the edge without adhesive electrodes, wired probes, or cloud video streaming.

---

## Development Status

| Subsystem | Status | Highlights |
| :--- | :---: | :--- |
| **Optical Cardiac Engine (`rPPG`)** | **Implemented** | MediaPipe 468-pt YCrCb skin patches, POS RGB projection, SOS bandpass (`0.75–2.5 Hz`), agreement-gated FFT/IBI estimator, RAKF |
| **Mechanical Cardiac Fallback (`rBCG`)** | **Implemented** | GFTT + KLT vertical head-recoil tracking, PCA periodicity selection, 53-bin RPD features, 34-subject $k$-means model (`K=40`, `top_k=1`) |
| **Multimodal Hysteresis Arbitrator** | **Implemented** | 4-state FSM (`WARMUP`, `RPPG_PRIMARY`, `RBCG_FALLBACK`, `HOLD_INVALID`), dual-threshold dwell timers, `1.5 s` cross-fade, `-1.0 dB` rBCG SNR floor |
| **Unified Workstation Pipeline & HUD** | **Implemented** | Single-pass MediaPipe execution (`~64–71 FPS` on CPU), YAML config (`configs/default.yaml`), OpenCV live HUD, synthetic fault toggle |
| **Offline Training & Fusion Benchmarks** | **Implemented** | Feature caching, subject-wise K-Means trainer, rBCG test suite, normal & optical-dropout fusion benchmarks |
| **Respiration Engine** | Experimental | Locked chest ROI, Farnebäck vertical flow, 0.1–0.6 Hz bandpass and FFT |
| **Behavioral Agitation (`Agitation`)** | *Planned* | MOG2 background subtraction + pose joint velocity + facial contraction metrics + Random Forest RASS scorer |
| **Bed-Zone Gating & Edge Deployment** | *Planned* | YOLOv8-Nano patient isolation, multi-threaded workers, FastAPI/WebSocket server, Next.js/uPlot dashboard, Jetson Nano (GStreamer/TensorRT) |

---

## Key Features

- **Optical Cardiac Engine (`rPPG` — Implemented):** MediaPipe Face Mesh extracts forehead and malar cheek skin masks in YCrCb space and computes spatial RGB means. A **Plane-Orthogonal-to-Skin (POS)** overlap-add projection ($L = 1.6\text{ s}$, with configurable single green-channel fallback) removes illumination drift and specular reflection before linear detrending, zero-phase 4th-order SOS Butterworth bandpass filtering ($0.75\text{–}2.5\text{ Hz}$), optional high-frequency `db4` DWT denoising, agreement-gated dual-domain HR estimation (fundamental-band FFT + IBI median with SNR/SQI scoring), and a Residual-Based Adaptive Kalman Filter (RAKF).
- **Mechanical Cardiac Fallback (`rBCG` — Implemented):** Runs continuously in parallel on the shared face bounding box using GFTT corner detection and sparse KLT vertical velocity tracking over a 30 s sliding window (15 s minimum warm-up). Applies bandpass filtering, PCA periodicity selection, 53-bin Relative Power Density (RPD) extraction, and nearest-centroid Euclidean matching against a 34-subject UBFC-rPPG $k$-means model (`K=40`, median-aggregated, `top_k=1`), with automatic training-free FFT fallback.
- **Hysteresis Multimodal Arbitrator (`Fusion` — Implemented):** Quality-gated 4-state controller that prioritizes `RPPG_PRIMARY`, transitions to `RBCG_FALLBACK` only after sustained optical degradation (`2.0 s` dwell) when mechanical `SNR >= -1.0 dB`, returns to rPPG above a higher recovery margin (`SNR >= +1.5 dB`, `SQI >= 0.35` for `2.5 s`) to prevent ping-ponging, and enters a safe `HOLD_INVALID` state (caching only verified clean readings for up to `10 s`) whenever both modalities fail.
- **Respiration** uses the shared face box to locate the chest and measures vertical motion independently of cardiac arbitration.
- **Behavioral Agitation Scoring (`Agitation` — Planned):** Combines MOG2 background subtraction, skeletal joint velocities, and facial contraction metrics via a Scikit-learn Random Forest classifier to output continuous Richmond Agitation-Sedation Scale (RASS) scores.
- **Privacy-by-Design Edge Execution:** Raw video frames reside strictly in volatile RAM buffers and are discarded immediately after 1D physiological extraction—zero disk writes, zero raw video export.

---

## Project Structure

Files marked **`[Implemented]`** are active in the current repository; files marked **`[Planned]`** represent upcoming modules in the full PatientWatch architecture.

```text
patientwatch/
├── configs/
│   ├── default.yaml               # [Implemented] Runtime settings (source, rPPG POS, rBCG, arbitrator, overlay)
│   └── edge_jetson.yaml           # [Planned] Overrides for Jetson Nano (GStreamer, TensorRT engine paths)
│
├── weights/                       # Saved binaries & trained models (gitignored)
│   ├── rbcg_kmeans.npz            # [Implemented] Frozen 34-subject K=40 median-aggregated RPD centroid model
│   ├── detection/                 # [Planned] Patient/bed-zone detector weights (YOLOv8-Nano / TensorRT)
│   └── rass_classifier.pkl        # [Planned] Trained Random Forest agitation classifier
│
├── src/
│   ├── ingestion/
│   │   ├── base_source.py         # [Implemented] Abstract frame source interface
│   │   ├── opencv_source.py       # [Implemented] Webcam / video file reader (workstation dev)
│   │   ├── gstreamer_source.py    # [Planned] Hardware-accelerated CSI/NVMM reader (Jetson deployment)
│   │   └── ring_buffer.py         # [Planned] Thread-safe bounded buffer (drops stale frames on overflow)
│   │
│   ├── vision/                    # [Planned] Dedicated multi-ROI vision layer (currently handled by Preprocessor)
│   │   ├── bed_gating.py          # [Planned] Primary patient isolation & bystander masking
│   │   ├── landmarks.py           # [Planned] Face mesh & pose landmark extraction
│   │   └── roi_dispatcher.py      # [Planned] Extracts & packages face, forehead/nose, torso, and joint ROIs
│   │
│   ├── engines/
│   │   ├── rppg/                  # [Implemented] Primary optical cardiac engine
│   │   │   ├── preprocessing.py   # [Implemented] MediaPipe Face Mesh, YCrCb skin masking & RGB/green averaging
│   │   │   ├── filtering.py       # [Implemented] Linear detrend, HF-safe DWT guard & cached SOS bandpass
│   │   │   ├── hr_estimation.py   # [Implemented] Fundamental-band FFT + IBI HR extraction & SQI/SNR scoring
│   │   │   ├── rakf.py            # [Implemented] Residual-based adaptive Kalman filter
│   │   │   └── engine.py          # [Implemented] Stateful causal RPPGEngine (POS / green projection wrapper)
│   │   │
│   │   ├── rbcg/                  # [Implemented] Mechanical head-recoil cardiac fallback
│   │   │   ├── tracker.py         # [Implemented] GFTT corner detection & KLT vertical tracking
│   │   │   ├── signal_proc.py     # [Implemented] Bandpass filtering & PCA periodicity selection
│   │   │   ├── features.py        # [Implemented] FFT to 53-bin Relative Power Density (RPD) vector
│   │   │   ├── estimator.py       # [Implemented] Euclidean nearest-centroid matching & FFT fallback
│   │   │   └── engine.py          # [Implemented] Stateful RBCGEngine managing tracking & windowed inference
│   │   │
│   │   ├── respiration/
│   │   │   ├── engine.py          # Sampling, quality gates and reading expiry
│   │   │   ├── roi.py             # Chest box anchoring
│   │   │   ├── optical_flow.py    # Dense vertical flow and texture
│   │   │   ├── signal_proc.py     # Resampling and filtering
│   │   │   └── estimator.py       # FFT and spectral purity
│   │   │
│   │   └── agitation/             # [Planned] Behavioral & sedation scoring engine
│   │       ├── motion_features.py # [Planned] Background subtraction, joint velocity & facial metrics
│   │       └── rass_scorer.py     # [Planned] Feature vector inference for RASS output
│   │
│   ├── fusion/
│   │   ├── arbitrator.py          # [Implemented] Hysteresis FSM arbitrating rPPG, rBCG & HOLD_INVALID
│   │   └── state_store.py         # [Planned] Thread-safe shared vital sign & waveform state container
│   │
│   ├── pipeline/
│   │   ├── orchestrator.py        # [Implemented] Wires source -> shared ROI -> rPPG + rBCG -> arbitrator -> HUD
│   │   └── workers.py             # [Planned] Thread worker definitions (ingestion, engines, telemetry)
│   │
│   ├── telemetry/
│   │   ├── local_overlay.py       # [Implemented] OpenCV debug HUD with live state badges & telemetry
│   │   ├── schemas.py             # [Planned] Standardized JSON payload definitions
│   │   └── server.py              # [Planned] Async FastAPI / WebSocket broadcaster (30 Hz)
│   │
│   └── utils/                     # [Planned] Shared utility modules
│       ├── buffers.py             # [Planned] Fixed-length causal sliding windows
│       ├── profiling.py           # [Planned] Per-stage latency timer decorators
│       └── logger.py              # [Planned] Structured runtime logging
│
├── scripts/                       # Offline workflows (never imported by live runtime)
│   ├── train_rbcg_clusters.py     # [Implemented] Extracts RPD caches & trains k-means model on UBFC-rPPG
│   ├── train_rass_model.py        # [Planned] Trains and serializes the agitation classifier
│   ├── evaluate_dataset.py        # [Planned] Unified multi-vital offline benchmark runner
│   └── export_tensorrt.py         # [Planned] Converts detector weights to edge runtime format
│
├── tests/                         # Benchmark & verification scripts
│   ├── test_rbcg.py               # [Implemented] Offline rBCG benchmark (K-Means vs. FFT on UBFC-rPPG)
│   ├── test_fusion.py             # [Implemented] Multimodal benchmark (Normal, ROI Loss & Optical Noise tests)
│   ├── test_rbcg_live.py          # [Implemented] Standalone live rBCG webcam/video verification
│   ├── test_rppg.py               # [Planned] Standalone rPPG unit & regression tests
│   └── test_pipeline.py           # [Planned] End-to-end integration tests
│
├── data/                          # Local datasets & offline feature caches (gitignored)
│   ├── ubfc_train/                # 34 UBFC-rPPG training subjects
│   ├── ubfc_test/                 # 8 held-out UBFC-rPPG test subjects
│   └── cache/                     # Precomputed .npz RPD caches for fast retraining/evaluation
│
├── dashboard/                     # [Planned] Decoupled Next.js / uPlot frontend UI
│
├── main.py                        # [Implemented] Single CLI entry point (reads configs/default.yaml)
├── requirements.txt
└── README.md
```

---

## Pipeline Data Flow

### Current cardiac and respiratory data flow

```text
Webcam / Video File (OpenCVSource)
   │
   ▼
[Shared Vision]     Preprocessor (MediaPipe Face Mesh + YCrCb Forehead/Cheek Skin Masking)
   ├──► [Respiration]   Face box → locked chest crop → vertical flow → filtered RR → local telemetry directly
   │
   ├──► [rPPG Engine]   RGB Mean ─► POS Projection (1.6 s) ─► SOS Bandpass (0.75–2.5 Hz) ─► FFT/IBI + SNR/SQI ─► RAKF
   │
   └──► [rBCG Engine]   Face BBox ─► GFTT + KLT Vertical Velocity (30 s) ─► PCA Periodicity ─► 53-bin RPD ─► K-Means (K=40)
   │
   ▼
[Arbitrator FSM]    ModalityArbitrator (Hysteresis Dwell Timers + -1.0 dB rBCG SNR Floor + HOLD_INVALID)
   │
   ▼
[Local Telemetry]   OpenCV Multimodal HUD (local_overlay.py) / Headless Console Telemetry
```

### Target End-to-End Edge Flow (Phase 2)

```text
Camera / Video Feed (OpenCV / GStreamer NVMM) ──► ring_buffer (maxsize=2)
   │
   ▼
[Vision]            YOLOv8-Nano Bed-Zone Gating ──► MediaPipe Face Mesh & Pose ──► roi_dispatcher
   ├──► [Cardiac Worker]     rPPG (POS + RAKF) ◄── Hysteresis Gate ──► rBCG (KLT + PCA + K-Means)
   └──► [Kinematic Worker]   Respiration (Farnebäck Dense Flow)  +  Agitation (MOG2 + Pose + RF)
   │
   ▼
[Fusion & UI]       arbitrator.py ──► state_store.py ──► FastAPI / WebSocket (30 Hz) ──► Next.js / uPlot Dashboard
```

---

## Installation & Setup

### 1. Prerequisites

- Python 3.9+
- Standard 30–60 FPS RGB webcam (or local UBFC-rPPG `.avi` benchmark videos)
- Target edge hardware (Phase 2): NVIDIA Jetson Nano (4 GB) with JetPack OS & Sony IMX219 CSI-2 camera

### 2. Environment Setup

```bash
git clone [https://github.com/](https://github.com/)<your-org>/patientwatch.git
cd patientwatch

python -m venv venv
# Windows (PowerShell / CMD):
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

python -m pip install -r requirements.txt
```

### 3. Sanity-Check Imports & Config

```bash
python -c "import yaml; from src.pipeline.orchestrator import PatientWatchOrchestrator; cfg = yaml.safe_load(open('configs/default.yaml')); print('Config & imports OK | rBCG model:', cfg['rbcg']['model_path'])"
```

---

## Running the Project & Individual Components

All commands below are run from the **project root directory**.

### 1. Run the Whole Unified Pipeline (`main.py`)

Reads all runtime defaults from `configs/default.yaml` (POS rPPG + K-Means rBCG `top_k=1` + Hysteresis Arbitrator + OpenCV HUD).

```bash
# Default webcam (index 0) with live HUD
python main.py

# Explicitly specify webcam or a recorded video file
python main.py --source 0
python main.py --source "data/ubfc_test/subject15/vid.avi"

# Run using training-free FFT instead of K-Means for rBCG
python main.py --source "data/ubfc_test/subject15/vid.avi" --rbcg-mode fft

# Run headless without OpenCV GUI window (prints 1 Hz telemetry to console)
python main.py --source "data/ubfc_test/subject15/vid.avi" --no-display
```

**Live HUD Keyboard Controls:**
- `f` — Toggle synthetic rPPG optical fault (verifies `RPPG_PRIMARY` $\rightarrow$ `RBCG_FALLBACK` / `HOLD_INVALID` handoff and recovery)
- `m` — Toggle rBCG inference mode live between `kmeans` and `fft`
- `r` — Reset preprocessor, rPPG/rBCG buffers, and arbitrator state
- `q` — Quit cleanly

---

### Respiratory webcam demo

Sit facing a steady camera at 0.6–1.5 m with your face and upper chest visible.
Use a frontal or angled view. Check that the rectangle below the chin covers
clothing with visible texture. Overhead views are outside this prototype's scope.

```powershell
.\.venv\Scripts\python.exe main.py --rr-debug
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_respiration.py -v
```

The normal HUD shows breaths/min and state. Debug mode adds a right-aligned,
auto-scaled plot of the last filtered velocity window and prints sample timings
in ms, excluding drawing and logging. Each engine call returns `latency_ms`.
Press **r** to reset all channels and **q** to exit.

The 120 × 80 crop stays fixed until the smoothed face position or size changes
by 20% of the anchored face dimension. A relock clears the signal history.
After 20 s of usable data, the engine estimates RR about once a second over up
to 30 s. It interpolates between valid samples at most 2 s apart and requires
at least 80% coverage of the 5 Hz grid. Longer gaps restart warm-up.

`HOLD` displays an old estimate for at most 12 s from acceptance. `INVALID`
suppresses the number. `STALE` marks expiry and `reason` retains the cause.
Missing motion cannot establish apnea. The thresholds in `configs/default.yaml`
are provisional. Compare `median` and `trimmed_mean` on the same recording
before tuning. Synthetic tests do not establish accuracy on people.

### 2. Train the rBCG K-Means Cluster Model (`scripts/train_rbcg_clusters.py`)

Trains `weights/rbcg_kmeans.npz` using strict subject-level train/validation splitting.

```bash
# Full extraction from raw UBFC-rPPG training videos + cache creation + training
python scripts/train_rbcg_clusters.py \
  --dataset "data/ubfc_train" \
  --cache-features data/cache/rbcg_train_34_cache.npz \
  --k-values 20 25 30 35 40 45 50 \
  --top-k 1 \
  --agg median \
  --valid-only \
  --refit-all \
  --output weights/rbcg_kmeans.npz

# Instant retrain (< 1 second) from an existing cached .npz feature file
python scripts/train_rbcg_clusters.py \
  --load-features rbcg_train_34_cache.npz \
  --k-values 40 \
  --top-k 1 \
  --agg median \
  --valid-only \
  --refit-all \
  --output weights/rbcg_kmeans.npz
```

---

### 3. Benchmark Standalone rBCG (`tests/test_rbcg.py`)

Evaluates K-Means vs. Training-Free FFT across unseen UBFC-rPPG test subjects.

```bash
# Run from raw test videos, cache features, and export per-window CSV
python tests/test_rbcg.py \
  --dataset "data/ubfc_test" \
  --model weights/rbcg_kmeans.npz \
  --top-k 1 \
  --cache-features rbcg_test_8_cache.npz \
  --save-csv rbcg_test_8_results.csv

# Instant re-evaluation (< 1 second) from cached test features
python tests/test_rbcg.py \
  --load-features rbcg_test_8_cache.npz \
  --model weights/rbcg_kmeans.npz \
  --top-k 1
```

---

### 4. Benchmark Unified Multimodal Fusion (`tests/test_fusion.py`)

Compares **rPPG Only**, **rBCG Only (Gated)**, and **Fused (Arbitrator)** on all held-out test subjects under normal operation and mid-video synthetic optical faults.

```bash
# 1. Normal video benchmark (no synthetic fault)
python tests/test_fusion.py --dataset "data/ubfc_test" --save-csv fusion_normal.csv

# 2. Optical ROI-loss stress test (drops rPPG skin ROI from 25s to 45s)
python tests/test_fusion.py --dataset "data/ubfc_test" --dropout 25 45 --fault-mode loss --save-csv fusion_dropout_loss.csv

# 3. Broadband optical noise stress test (injects RGB illumination noise from 25s to 45s)
python tests/test_fusion.py --dataset "data/ubfc_test" --dropout 25 45 --fault-mode noise --save-csv fusion_dropout_noise.csv
```

---

### 5. Planned Phase 2 Commands *(Not Yet Implemented)*

```bash
# Jetson Nano edge deployment (GStreamer NVMM + TensorRT)
python main.py --config configs/edge_jetson.yaml

# Offline RASS classifier training & TensorRT export
python scripts/train_rass_model.py
python scripts/export_tensorrt.py
```

---

## Configuration & Arbitration Reference (`configs/default.yaml`)

All active hyperparameters are centralized in `configs/default.yaml`:

| Section | Key Parameters | Default Value | Role |
| :--- | :--- | :---: | :--- |
| **`rppg`** | `method` / `pos_window_seconds` | `"pos"` / `1.6 s` | Plane-Orthogonal-to-Skin RGB projection (`"green"` also supported) |
| **`rppg`** | `window_seconds` / `min_window_seconds` | `10.0 s` / `5.0 s` | Causal sliding window & startup warm-up span |
| **`rppg`** | `low_hz` – `high_hz` | `0.75 – 2.5 Hz` | Cardiac passband (`45 – 150 BPM`) |
| **`rbcg`** | `mode` / `model_path` / `top_k` | `"kmeans"` / `weights/rbcg_kmeans.npz` / `1` | Frozen 34-subject K=40 nearest-centroid deployment config |
| **`rbcg`** | `window_seconds` / `min_window_seconds` | `30.0 s` / `15.0 s` | Mechanical recoil tracking window & warm-up |
| **`arbitrator`** | `rppg_degrade_snr_db` / `rppg_recover_snr_db` | `0.0 dB` / `+1.5 dB` | Asymmetric optical SNR thresholds preventing ping-ponging |
| **`arbitrator`** | `rbcg_enter_snr_db` / `rbcg_exit_snr_db` | `-1.0 dB` / `-1.5 dB` | Calibrated mechanical SNR floor rejecting noisy windows into `HOLD_INVALID` |
| **`arbitrator`** | `degrade_dwell_s` / `recover_dwell_s` | `2.0 s` / `2.5 s` | Sustained dwell timers before switching modalities |
| **`arbitrator`** | `hold_max_s` / `blend_seconds` | `10.0 s` / `1.5 s` | Max clean-HR hold duration & smooth handoff cross-fade |

### Arbitrator States

- **`WARMUP`:** Initial buffer fill (`5 s` for rPPG, `15 s` for rBCG) until at least one modality clears its SNR/SQI lock gate.
- **`RPPG_PRIMARY`:** Default active modality during clean optical tracking while rBCG stays warm in the background.
- **`RBCG_FALLBACK`:** Engages after sustained optical degradation (`2.0 s`) when mechanical rBCG is valid with `SNR >= -1.0 dB`.
- **`HOLD_INVALID`:** Engages when both optical and mechanical quality gates fail; holds the last verified clean HR for up to `10.0 s` before flagging `SIGNAL INVALID`.

---

## Validated Benchmark Results (UBFC-rPPG)

Evaluated strictly on **8 held-out unseen test subjects** (`data/ubfc_test`, zero overlap with the 34 training subjects in `data/ubfc_train`).

### 1. Standalone rBCG Model (`tests/test_rbcg.py`, `Valid Only`, `n = 362` Windows)

| Method | Pooled MAE | RMSE | Bias | Pearson $r$ | $\le 5$ BPM | $\le 10$ BPM | Macro MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K-Means (`K=40`, `median`, `top_k=1`)** | **`5.12 BPM`** | **`11.99 BPM`** | **`-3.42`** | **`0.630`** | **`84.5%`** | **`88.1%`** | **`5.38 BPM`** |
| Training-Free FFT Baseline | `7.73 BPM` | `21.21 BPM` | `-7.18` | `0.260` | `84.8%` | `87.3%` | `8.22 BPM` |

### 2. Unified Multimodal Cardiac Pipeline (`tests/test_fusion.py`, `n = 422` Ticks)

| Scenario | Modality | Coverage | MAE (BPM) | RMSE (BPM) | Pearson $r$ | $\le 5$ BPM | $\le 10$ BPM | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal (No Fault)** | rPPG Only (POS) | `97.6%` | `1.36` | `2.04` | `0.989` | `97.3%` | `99.3%` | `15.57 ms/fr` |
| | rBCG Only (Gated) | `68.2%` | `5.91` | `11.22` | `0.686` | `67.4%` | `87.2%` | `(64.2 FPS)` |
| | **Fused (Arbitrator)** | **`97.4%`** | **`1.40`** | **`2.16`** | **`0.988`** | **`96.1%`** | **`99.0%`** | |
| **ROI Loss (`25–45 s` only)** | rPPG Only (POS) | `5.0%` | `1.73` | `2.28` | `0.987` | `100.0%` | `100.0%` | `14.13 ms/fr` |
| | rBCG Only (Gated) | `58.5%` | `9.40` | `16.71` | `0.498` | `54.8%` | `80.6%` | `(70.8 FPS)` |
| | **Fused (Arbitrator)** | **`89.9%`** | **`6.17`** | **`10.99`** | **`0.777`** | **`60.1%`** | **`88.8%`** | |
| **Optical Noise (`25–45 s` only)** | rPPG Only (POS) | `93.7%` | `8.91` | `12.23` | `0.550` | `42.3%` | `68.5%` | `15.39 ms/fr` |
| | rBCG Only (Gated) | `58.5%` | `9.40` | `16.71` | `0.498` | `54.8%` | `80.6%` | `(65.0 FPS)` |
| | **Fused (Arbitrator)** | **`89.9%`** | **`5.69`** | **`10.28`** | **`0.801`** | **`61.5%`** | **`89.5%`** | |

---

## Live Camera & Lighting Notes

- **Avoid strong backlighting:** Windows or bright lamps behind the subject force webcam auto-exposure down, putting the face in shadow and lowering optical rPPG SNR below `0.0 dB` (keeping the HUD in `WARMUP` until rBCG finishes its 15 s buffer). Position diffuse light in front of the subject's face.
- **Recommended external camera settings:** For reliable live optical and mechanical measurements, use a steady 30–60 FPS USB UVC camera mounted on a rigid tripod with manual exposure and white-balance lock enabled where supported.
- **Offline feature caches (`.npz`):** Precomputed RPD caches (`rbcg_train_34_cache.npz`, `rbcg_test_8_cache.npz`) are strictly offline artifacts for fast model retraining and evaluation—they are not required by `main.py` at live runtime (only `weights/rbcg_kmeans.npz` is loaded).

---

## Tech Stack

- **Computer Vision:** OpenCV, MediaPipe (Face Mesh implemented; Pose & YOLOv8-Nano planned)
- **Signal Processing:** NumPy, SciPy, PyWavelets
- **Machine Learning:** Scikit-learn ($k$-means clustering implemented; Random Forest planned)
- **Configuration:** PyYAML (`configs/default.yaml`)
- **Edge Acceleration (Planned):** NVIDIA TensorRT (FP16), GStreamer (`nvarguscamerasrc` / `NVMM`)
- **Backend & UI (Planned):** FastAPI, Uvicorn, WebSockets, Next.js, Tailwind CSS, uPlot

---

## Clinical Disclaimer

PatientWatch is an assistive contactless Early Warning System (EWS) prototype developed for academic research and triage monitoring. It is not a certified medical device and is not intended to replace diagnostic multi-lead electrocardiography or clinical-grade patient monitors.

## Team

Developed at the **Department of Computer Science and Engineering, NSS College of Engineering, Palakkad**:

- Karthik Dileep
- Nandhanan TK
- Rajath Raj KT
- Sreenath S
