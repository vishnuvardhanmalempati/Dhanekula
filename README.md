# Tuberculosis AI/ML Chest X-Ray Diagnostic System

A production-ready, clinical decision support system for automated Tuberculosis (TB) screening using Frontal Chest Radiographs (CXRs). The system is fully compatible with Windows and is optimized for low-latency, low-RAM edge deployment on the NVIDIA Jetson Nano.

---

## Key Features

1. **High-Accuracy Deep Learning**: Uses a lightweight **MobileNetV3-Large** or **EfficientNet-B0** backbone pretrained on ImageNet and fine-tuned on clinical chest X-rays.
2. **Explainable AI (Grad-CAM)**: Generates visual saliency maps showing the specific radiographic regions (e.g. consolidations, cavitations, infiltrates) that influenced the model's decision.
3. **Clinical Reporting**: Automated compilation of print-ready clinical PDF reports with patient info, AI prediction confidence, original X-ray, and Grad-CAM overlay side-by-side.
4. **Patient Database & Registry**: Local SQLite database logging scans, prediction metrics, and doctor notes to track patients over time.
5. **Interactive Dashboard**: Modern, premium Streamlit UI providing a portal for diagnostic uploads, patient records, and performance analytics.
6. **Edge Optimizations**: 
   - Model converted to **ONNX Runtime** format with static/dynamic dimensions.
   - Script included for **TensorRT engine compilation** (`.engine`).
   - PyTorch-free inference script using only OpenCV and NumPy, minimizing RAM overhead on edge devices like the 4GB Jetson Nano.
7. **Performance Benchmarking**: Utility measuring latency (ms), throughput (FPS), and RAM/VRAM footprint for PyTorch and ONNX Runtime.

---

## System Architecture

```
c:/DATA/PROJECTS/TB/
├── data/                      # Dataset and generated reports (local, gitignored)
│   ├── extracted/             # Extracted raw NIH CXR images
│   ├── patient_records.db     # SQLite patient logging database
│   ├── temp/                  # Temporary image files and Grad-CAM outputs
│   └── reports/               # Compiled PDF clinical reports
├── models/                    # Checkpoints (.pth), ONNX model, and TRT engine
│   ├── metrics_mobilenet_v3.json
│   ├── training_history_mobilenet_v3.png
│   ├── confusion_matrix_mobilenet_v3.png
│   └── roc_curve_mobilenet_v3.png
├── src/                       # Source modules
│   ├── __init__.py
│   ├── data_loader.py         # NIH Dataset downloader, preprocessor & split manager
│   ├── model.py               # MobileNetV3 and EfficientNet-B0 network configurations
│   ├── train.py               # Model training, validation, and testing loops
│   ├── explain.py             # Hooks implementation for Grad-CAM overlay
│   ├── report_generator.py    # PDF document template engine (ReportLab)
│   ├── database.py            # SQLite helper classes for patient monitoring
│   ├── benchmark.py           # Execution latency and memory footprint analyzer
│   ├── optimize.py            # ONNX export and TensorRT compilation script
│   ├── deploy_jetson.py       # Optimized PyTorch-free inference for Jetson Nano
│   └── dashboard.py           # Streamlit clinical UI portal
├── requirements.txt           # Package dependencies
├── setup_env.bat              # Automated Windows setup script
├── main.py                    # End-to-end pipeline orchestrator
└── README.md                  # Comprehensive developer documentation
```

---

## Installation & Setup

### Windows Setup
To set up the project on a Windows machine, double-click the `setup_env.bat` script or run the following commands in your terminal:

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.venv\Scripts\activate

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

---

## Running the End-to-End Pipeline

To download the dataset, train the model, evaluate it on the test set, export to ONNX, generate sample Grad-CAM overlays, and run the hardware benchmarks, execute the orchestrator script:

```bash
# Activate virtual environment if not already activated
.venv\Scripts\activate

# Run pipeline (Default model: MobileNetV3-Large, Epochs: 15)
python main.py --model mobilenet_v3 --epochs 15 --batch-size 16
```

The orchestrator will:
1. Initialize the patient SQLite database.
2. Download the NLM Montgomery County dataset (~31.6 MB) from NIH servers.
3. Split the dataset (70% Train, 15% Val, 15% Test) with stratified class distribution.
4. Train the model with early stopping.
5. Generate training curves, test set confusion matrices, and ROC curves in the `models/` folder.
6. Export the weights to ONNX format.
7. Generate Grad-CAM overlays for test images.
8. Compile a sample diagnostic PDF report.
9. Benchmark the latency/throughput of the model on CPU and GPU (if CUDA is available).

---

## Clinical Web Dashboard UI

To run the Streamlit dashboard:

```bash
streamlit run src/dashboard.py
```

This starts a local development server. Open your web browser and go to `http://localhost:8501`. 
The dashboard contains three primary modules:
- **Diagnostic Portal**: Upload chest X-rays, input patient information, adjust the classification threshold slider, run AI diagnosis, view Grad-CAM overlay, add doctor comments, log the case to SQLite, and download the print-ready PDF report.
- **Patient Database**: View historical records, search by patient ID/name, inspect chest radiographs/Grad-CAM overlays, edit clinical remarks, and download updated PDF reports.
- **System Analytics & Benchmarks**: Review detailed validation statistics (sensitivity, specificity, F1, ROC curves) and execute a live hardware benchmark test.

---

## Edge Optimization & Jetson Nano Deployment

### 1. ONNX Optimization
Converting the model to ONNX reduces graph redundancy and allows optimized inference using ONNX Runtime. The model is automatically converted when running `main.py` or can be run manually using:
```bash
python src/optimize.py models/best_tb_model_mobilenet_v3.pth mobilenet_v3 models/best_tb_model_mobilenet_v3.onnx
```

### 2. TensorRT Engine Compilation
TensorRT optimizes deep learning models specifically for NVIDIA GPUs (like the Maxwell GPU on Jetson Nano). To compile the ONNX model into a TensorRT engine:
```bash
# On your Jetson Nano, run:
/usr/src/tensorrt/bin/trtexec --onnx=models/best_tb_model_mobilenet_v3.onnx --saveEngine=models/best_tb_model_mobilenet_v3.engine --fp16
```
*(Or use the automated check inside `src/optimize.py` which searches for the trtexec compiler and executes it).*

### 3. Edge Inference Deployment
The edge inference module `src/deploy_jetson.py` is written to be **completely independent of PyTorch/Torchvision**. It loads images, resizes, and normalizes them using only OpenCV and NumPy, then feeds them to ONNX Runtime. This saves roughly **400-500 MB of RAM**, preventing Out-of-Memory (OOM) crashes on edge devices.

Run inference on the Jetson Nano:
```bash
python src/deploy_jetson.py models/best_tb_model_mobilenet_v3.onnx data/temp/temp_sample.png
```

---

## Database Schema (SQLite)

The SQLite database (`data/patient_records.db`) consists of two tables:
1. **patients**: Tracks demographic details.
   - `patient_id` (TEXT UNIQUE)
   - `name` (TEXT)
   - `age` (INTEGER)
   - `gender` (TEXT)
2. **scans**: Logs each diagnostic chest radiograph.
   - `patient_id` (TEXT, Foreign Key)
   - `scan_date` (TEXT)
   - `image_path` (TEXT)
   - `prediction_score` (REAL)
   - `prediction_label` (TEXT)
   - `gradcam_path` (TEXT)
   - `doctor_notes` (TEXT)
