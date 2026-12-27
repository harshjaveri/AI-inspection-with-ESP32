# AI Visual Quality Inspection & ESP32 Conveyor System

End-to-end visual defect detection and automated physical sorting platform combining **PyTorch / timm** deep learning (`ResNet18`, `EfficientNet-B0`, `MobileNetV3-Small`), unsupervised **PaDiM/PatchCore-style** anomaly detection, **YOLO** object detection, OpenCV contour tracking, and **ESP32** dual-motor conveyor control.

Users create product profiles in a Streamlit dashboard, upload or capture `GOOD` (flawless) and `BAD` (defective) images without bounding-box annotations, train models locally on CUDA GPU or CPU, and run live closed-loop sorting over USB serial (`COM` / `/dev/ttyUSB*`).

---

## Core Capabilities

1. **Multi-Product Inspection Management**
   - Separate workspaces, datasets, trained model versions, and SQLite audit histories per product.
   - Pre-training dataset validation checks (minimum sample counts, class imbalance, MD5 duplicate detection).
2. **Local Model Training & Anomaly Detection**
   - Supervised binary transfer learning (`resnet18`, `efficientnet_b0`, `mobilenetv3_small_100`) with early stopping and data augmentations.
   - Unsupervised `GOOD`-only spatial anomaly heatmaps via multi-scale ResNet patch distributions (`ml/anomaly_detector.py`).
   - YOLO detection (`ml/yolo_detector.py`) that boxes each product as good/bad, or boxes the defects themselves.
   - Held-out evaluation metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix.
3. **Real-Time Conveyor Vision & Hardware Control**
   - Non-blocking dual-thread capture and CUDA inference (`core/live_vision_worker.py`) serving a loopback MJPEG HUD (`~30 FPS`).
   - Fast downscaled OpenCV Canny / Difference-of-Gaussians object contour localization (`~1.7 ms`).
   - Closed-loop ESP32 controller (`firmware/esp32_inspection_controller/`) driving Dual-IR optical sensors (`GPIO 4` / `GPIO 14`), dual DC motors via L298N (`PWM`), and an SG90/MG90S servo gate (`170°` Accept / `120°` Reject) with a `3.0 s` chute clear dwell and `4.0 s` timeout fail-safe.
4. **Audit Trail & Simulator Fallback**
   - SQLite inspection logs with manual auditor override and CSV export.
   - Built-in virtual hardware simulator (`HardwareController(simulate=True)`) when no ESP32 is connected.

---

## Repository Structure

```text
.
├── app.py                     # 5-tab Streamlit web dashboard & MJPEG live view
├── app_factory.py             # Composition root / dependency wiring
├── live_inspect.py            # Standalone DirectShow OpenCV live inspection runner
├── image_extract.py           # Video-to-frame extraction utility
├── run_live.bat / .ps1        # Quick launchers for live_inspect.py
├── config/                    # Global paths, thresholds, device, logging setup
├── core/                      # Domain managers, inference/training/decision engines, live worker, serial driver
├── ml/                        # PyTorch classifiers, PaDiM anomaly detector, transforms, trainer, evaluator
├── models/                    # Dataclasses and enums
├── storage/                   # Filesystem image/model storage & SQLite metadata store
├── firmware/
│   ├── esp32_inspection_controller/  # Production ESP32 sketch, pinout README, wiring diagram
│   └── tests/                        # Bench calibration sketches (motors, IR, servo, LEDs, cycle)
├── scripts/                   # CLI utilities (train_cli, inspect_cli, hardware console, synthetic data)
├── tests/                     # Automated pytest unit & integration suite
└── requirements.txt
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Web Dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 3. Optional Standalone Live Camera Script

```bash
python live_inspect.py
```

### 4. CLI Tools

```bash
# Train a supervised model via CLI
python -m scripts.train_cli --product ballpoint-pen --backbone resnet18 --epochs 15

# Run batch or single-image inspection via CLI
python -m scripts.inspect_cli --product ballpoint-pen --dir path/to/images/

# Interactive ESP32 hardware diagnostic console
python -m scripts.test_esp32_hardware --port COM3

# Generate a synthetic sample dataset for quick testing
python -m scripts.generate_synthetic_dataset --product metal-washer --good 20 --bad 20
```

### 5. YOLO Detection

| Mode | YOLO boxes | Labelling work | Use when |
| :--- | :--- | :--- | :--- |
| `item` (default) | each product, as `good` or `bad` | none, boxes are found automatically | the product sits on a plain background |
| `defect` | each defect, by type | draw boxes on every BAD image | you must show *where* the defect is |

```bash
python -m scripts.train_cli --product ballpoint-pen --type yolo --epochs 50
python -m scripts.inspect_cli --product ballpoint-pen --dir path/to/images/ --save-dir results/
python live_inspect.py --product ballpoint-pen --esp32
```

**Item mode:** after training, open `data/products/<product>/yolo_dataset/autolabel_preview.jpg`. If the boxes are wrong, the model is wrong. Images where the product cannot be separated from the background are skipped and listed in the log.

**Defect mode:** draw boxes in a tool that exports YOLO format (LabelImg, Label Studio, Roboflow). Put `<image-name>.txt` for each BAD image, plus `classes.txt` (one defect name per line), in `data/products/<product>/labels/`, then add `--yolo-mode defect`. BAD images without a label file are skipped.

**Verdicts**
- Any bad product, or any defect box over the threshold, is REJECT. One bad item in view rejects the frame.
- Item mode never passes an empty or uncertain view. On an ESP32 trigger those are sent to the reject chute.
- Defect mode passes a triggered frame when no defect is found, so it cannot tell a flawless product from a missing one.

**Evaluation:** data is split 70/15/15. The threshold is tuned on validation; reported metrics use only the test split. A small test split is a rough estimate: in a synthetic trial, a model scoring 100% on 24 test images caught only 80 of 100 defects in fresh ones. Aim for 100+ test images. Exact duplicate files are removed first, but neighbouring frames from one video are not: put different physical items in your test photos, or scores will look too good.

The ESP32 firmware and serial protocol are unchanged.

### 6. Run Tests

```bash
python -m pytest -q
```

---

## Contributors

| Contributor | Role |
| :--- | :--- |
| **Harsh Javeri** ([@harshjaveri](https://github.com/harshjaveri)) | Software, AI Vision Pipeline & System Integration |
| **Arpan Topiwala** | Hardware, Conveyor Assembly & ESP32 Electronics |

---

## License Note

This project is MIT licensed. The optional `ultralytics` package and its pretrained YOLO weights are **AGPL-3.0**: distributing or hosting a version that uses them carries AGPL obligations unless you hold an Ultralytics Enterprise licence.
