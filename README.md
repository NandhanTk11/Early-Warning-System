# PatientWatch

**A Computer Vision-Based Edge Architecture for Motion-Resilient, Contactless Patient Monitoring**

PatientWatch is an edge-native physiological Early Warning System (EWS) designed for critical care environments (ICUs, NICUs, burn units, and isolation wards). Using a single monocular RGB camera, it extracts multi-modal vital signs—**Heart Rate (HR)**, **Respiratory Rate (RR)**, and **Behavioral Agitation (RASS)**—locally at the edge without adhesive electrodes, wired probes, or cloud video streaming.

## Key Features

* **Optical Cardiac Engine (`rPPG`):** Green-channel spatial averaging paired with Daubechies-4 (`db4`) Discrete Wavelet Transform (DWT) VisuShrink denoising, dual-stage Butterworth bandpass filtering ($0.75\text{–}2.5\text{ Hz}$), and a Residual-Based Adaptive Kalman Filter (RAKF).

* **Mechanical Cardiac Fallback (`rBCG`):** Quality-gated fallback triggered when optical $SNR < 0.0\text{ dB}$ (motion artifacts, lighting shifts, or melanin attenuation). Uses GFTT + sparse KLT vertical head-recoil tracking, PCA periodicity selection, Relative Power Density (RPD) features, and unsupervised $k$-means clustering.

* **Mask-Resilient Respiration (`Respiration`):** Farnebäck dense optical flow over the thoracic ROI ($0.15\text{–}0.4\text{ Hz}$) to track breathing independently of facial occlusions.

* **Behavioral Agitation Scoring (`Agitation`):** Combines MOG2 background subtraction, skeletal joint velocities, and facial contraction metrics via a Scikit-learn Random Forest classifier to output continuous Richmond Agitation-Sedation Scale (RASS) scores.

* **Privacy-by-Design Edge Execution:** Raw video frames reside strictly in volatile ring buffers and are discarded immediately after 1D physiological extraction—zero disk writes, zero raw video export.

* **Low-Latency Concurrency:** Decoupled multi-threaded ingestion, DSP execution, and asynchronous FastAPI/WebSocket telemetry broadcasting at 30 Hz.

## Project Structure

```
patientwatch/
├── configs/
│   ├── default.yaml               # Runtime settings (camera source, ROI params, window lengths)
│   └── edge_jetson.yaml           # Overrides for Jetson Nano (GStreamer, TensorRT engine paths)
│
├── weights/                       # Saved binaries & trained models (gitignored)
│   ├── detection/                 # Patient/bed-zone detector weights (e.g., YOLOv8-Nano / TRT)
│   ├── rbcg_centroids.pkl         # Trained k-means RPD cluster centroids
│   └── rass_classifier.pkl        # Trained agitation classifier
│
├── src/
│   ├── ingestion/
│   │   ├── base_source.py         # Abstract frame source interface
│   │   ├── opencv_source.py       # Webcam / dataset video file reader (workstation dev)
│   │   ├── gstreamer_source.py    # Hardware-accelerated CSI/NVMM reader (Jetson deployment)
│   │   └── ring_buffer.py         # Thread-safe bounded buffer (drops stale frames on overflow)
│   │
│   ├── vision/
│   │   ├── bed_gating.py          # Primary patient isolation & bystander masking
│   │   ├── landmarks.py           # Face mesh & pose landmark extraction
│   │   └── roi_dispatcher.py      # Extracts & packages face, forehead/nose, torso, and joint ROIs
│   │
│   ├── engines/
│   │   ├── rppg/                  # Primary optical cardiac engine
│   │   │   ├── preprocessing.py   # Skin masking & green-channel spatial averaging
│   │   │   ├── filtering.py       # DWT denoising & bandpass filtering
│   │   │   ├── hr_estimation.py   # Time/frequency HR extraction & SQI/SNR scoring
│   │   │   └── rakf.py            # Residual-based adaptive Kalman filter
│   │   │
│   │   ├── rbcg/                  # Mechanical head-recoil cardiac fallback
│   │   │   ├── tracker.py         # GFTT corner detection & KLT vertical tracking
│   │   │   ├── signal_proc.py     # Bandpass filtering & PCA periodicity selection
│   │   │   ├── features.py        # FFT to Relative Power Density (RPD) vector
│   │   │   └── estimator.py       # Euclidean distance matching against k-means centroids
│   │   │
│   │   ├── respiration/           # Thoracic kinematic engine
│   │   │   ├── optical_flow.py    # Dense optical flow over torso ROI
│   │   │   └── rr_estimation.py   # Bandpass filtering & breathing rate calculation
│   │   │
│   │   └── agitation/             # Behavioral & sedation scoring engine
│   │       ├── motion_features.py # Background subtraction, joint velocity & facial metrics
│   │       └── rass_scorer.py     # Feature vector inference for RASS output
│   │
│   ├── fusion/
│   │   ├── arbitrator.py          # Quality-gated switching/fusion between rPPG and rBCG
│   │   └── state_store.py         # Thread-safe shared vital sign & waveform state container
│   │
│   ├── pipeline/
│   │   ├── workers.py             # Thread worker definitions (ingestion, engines, telemetry)
│   │   └── orchestrator.py        # Startup, shutdown, and inter-thread queue wiring
│   │
│   ├── telemetry/
│   │   ├── schemas.py             # Standardized JSON payload definitions
│   │   ├── server.py              # Async API / WebSocket broadcaster
│   │   └── local_overlay.py       # Optional OpenCV debug window for local testing
│   │
│   └── utils/
│       ├── buffers.py             # Fixed-length causal sliding windows
│       ├── profiling.py           # Per-stage latency timer decorators
│       └── logger.py              # Structured runtime logging
│
├── scripts/                       # Offline workflows (never imported by live runtime)
│   ├── train_rbcg_clusters.py     # Builds k-means RPD model from synchronized ECG datasets
│   ├── train_rass_model.py        # Trains and serializes the agitation classifier
│   ├── evaluate_dataset.py        # Offline benchmark runner (MAE, RMSE, correlation, yield)
│   └── export_tensorrt.py         # Converts detector weights to edge runtime format
│
├── dashboard/                     # Frontend UI (kept decoupled from Python backend)
│   └── ...
│
├── tests/                         # Unit & integration tests per module
│   ├── test_rppg.py
│   ├── test_rbcg.py
│   ├── test_fusion.py
│   └── test_pipeline.py
│
├── main.py                        # Single CLI entry point (selects config & run mode)
├── requirements.txt
└── README.md

```

## Pipeline Data Flow

```
Camera / Video Feed (30 FPS)
   │
   ▼
[Ingestion]      base_source (OpenCV / GStreamer NVMM) ──► ring_buffer (maxsize=2)
   │
   ▼
[Vision]         YOLOv8-Nano Bed-Zone Gating ──► MediaPipe Face Mesh & Pose ──► roi_dispatcher
   │
   ├──► [Cardiac Worker]     rPPG (Green-Channel DWT-RAKF) ◄── SQI Gate ──► rBCG (KLT + PCA + k-means)
   │
   └──► [Kinematic Worker]   Respiration (Farnebäck Dense Flow)  +  Agitation (MOG2 + Pose + RF)
   │
   ▼
[Fusion]         arbitrator.py (SNR/SQI Handover) ──► state_store.py
   │
   ▼
[Telemetry]      FastAPI / Uvicorn WebSocket (30 Hz) ──► Next.js / uPlot Dashboard

```

## Quick Start (Workstation Development)

### 1. Prerequisites

* Python 3.9+

* Standard 30 FPS RGB webcam (or local benchmark video files)

* Target edge hardware (Phase 2): NVIDIA Jetson Nano (4 GB) with JetPack OS & Sony IMX219 CSI-2 camera

### 2. Installation

```
git clone https://github.com/<your-org>/patientwatch.git
cd patientwatch

python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt

```

### 3. Configuration

Edit `configs/default.yaml` to set your video source (webcam index or video path), sampling rate (`30` FPS), and active engines. For Jetson Nano deployment, pass `configs/edge_jetson.yaml` to enable GStreamer NVMM ingestion and TensorRT engine paths.

### 4. Running the Pipeline

```
# Run with default workstation configuration
python main.py --config configs/default.yaml

# Run with local OpenCV debug overlay
python main.py --config configs/default.yaml --overlay

# Run on NVIDIA Jetson Nano (Phase 2)
python main.py --config configs/edge_jetson.yaml

```

### 5. Running Tests & Offline Evaluation

```
# Run unit tests
pytest tests/

# Evaluate on a local benchmark dataset (e.g., PURE or UBFC-rPPG)
python scripts/evaluate_dataset.py --config configs/default.yaml --dataset /path/to/dataset

```

## Tech Stack

* **Computer Vision:** OpenCV, MediaPipe (Face Mesh & Pose), YOLOv8-Nano

* **Signal Processing:** NumPy, SciPy, PyWavelets, Numba (`@jit(nopython=True)`)

* **Machine Learning:** Scikit-learn (k-means clustering, Random Forest)

* **Edge Acceleration (Target):** NVIDIA TensorRT (FP16), GStreamer (`nvarguscamerasrc` / `NVMM`)

* **Backend & UI:** FastAPI, Uvicorn, WebSockets, Next.js, Tailwind CSS, uPlot

## Clinical Disclaimer

PatientWatch is an assistive contactless Early Warning System (EWS) prototype developed for academic research and triage monitoring. It is not a certified medical device and is not intended to replace diagnostic multi-lead electrocardiography or clinical-grade patient monitors.

## Team

Developed at the **Department of Computer Science and Engineering, NSS College of Engineering, Palakkad**:

* Karthik Dileep

* Nandhanan TK

* Rajath Raj KT

* Sreenath S