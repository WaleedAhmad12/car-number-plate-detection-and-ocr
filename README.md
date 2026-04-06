# License Number Plate Detection with YOLOv11

A YOLOv11-based system that detects and reads vehicle license plates in images and videos, with optional OCR and persistent object tracking.

## Features

- License plate detection on images and videos using YOLOv11
- OCR support — reads and displays plate text above each detected box
- Persistent tracking — assigns a unique ID to each plate across video frames
- Model training with custom datasets from Roboflow
- Automatic weight download from Google Drive if missing locally
- Weights & Biases integration for training metrics

## Tech Stack

| Component | Tool |
|-----------|------|
| Model | YOLOv11n (Ultralytics) |
| Dataset | Roboflow |
| OCR | EasyOCR |
| Experiment Tracking | Weights & Biases |
| Model Storage | Google Drive |
| Language | Python 3.8+ |

---

## Setup

### 1. Clone the repository
```bash
git clone <repo-url>
cd license_number_plate_detection_yolo
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Install GPU PyTorch (optional but recommended)
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## Project Structure

```
license_number_plate_detection_yolo/
├── train.py                 # Training script
├── predict_image.py         # Image inference script
├── predict_video.py         # Video inference script
├── requirements.txt
├── README.md
├── data/
│   ├── test_images/         # Input images
│   ├── test_videos/         # Input videos
│   ├── predicted_images/    # Output image predictions
│   └── predicted_videos/    # Output video predictions
├── models/
│   └── best.pt              # Trained model weights (auto-downloaded if missing)
├── weights/
│   └── yolo11n.pt           # Base weights for training (auto-downloaded if missing)
└── utils/
    ├── __init__.py
    ├── args.py              # Argument parsers
    └── utils.py             # All helper functions
```

---

## Training

`weights_check()` runs automatically before training starts — if `yolo11n.pt` is not found in the `weights/` folder it will be downloaded from Google Drive first.

```powershell
python train.py --WANDB_API_KEY your_key_here
```

Full command with all options:
```powershell
python train.py --WANDB_API_KEY your_key_here --weights weights/yolo11n.pt --epochs 20 --batch 8 --imgsz 640 --device cuda --project-name Object_detection --run-name yolo11n_gpu
```

### Training parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--WANDB_API_KEY` | Required | Your Weights & Biases API key |
| `--weights` | `weights/yolo11n.pt` | Base weights to start training from |
| `--epochs` | `20` | Number of training epochs |
| `--batch` | `8` | Batch size |
| `--imgsz` | `640` | Input image size |
| `--device` | `cuda` | `cuda` or `cpu` |
| `--project-name` | `Object_detection` | Project folder name |
| `--run-name` | `yolo11n_gpu` | Name for this training run |

### What happens during training
1. Downloads the dataset from Roboflow
2. Logs in to Weights & Biases
3. Checks for base weights — downloads from Google Drive if missing
4. Trains YOLOv11 and logs all metrics to W&B
5. Saves the best model weights automatically

---

## Image Inference

Detect license plates in a single image (local file or URL):

```powershell
python predict_image.py --image "" --weights models/best.pt --conf 0.25 --save data/predicted_images
```

With OCR — reads and displays the plate text on the label:
```powershell
python predict_image.py --image "" --weights models/best.pt --conf 0.25 --save data/predicted_images --ocr   
```

### Image parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--image` | Sample URL | Local path or URL to the image |
| `--image-output` | `data/test_images` | Where to save a downloaded input image |
| `--weights` | `models/best.pt` | Path to model weights |
| `--imgsz` | `640` | Inference image size |
| `--conf` | `0.25` | Confidence threshold (0.0 – 1.0) |
| `--save` | `data/predicted_images` | Where to save the output image |
| `--ocr` |enable OCR plate reading |

### Output
- Without `--ocr`: label shows class name + confidence e.g. `license_plate 0.91`
- With `--ocr`: label shows plate text + confidence e.g. `ABC 123 0.91`

---

## Video Inference

Video inference uses persistent tracking — each plate is assigned a unique ID and followed across frames.

Basic (tracking only, no OCR):
```powershell
python predict_video.py --video "" --weights models/best.pt --conf 0.5 --save data/predicted_videos --output-name result.mp4   
```

With OCR — shows plate text on each box:
```powershell
python predict_video.py --video "" --weights models/best.pt --conf 0.5 --save data/predicted_videos --output-name result.mp4 --ocr   
```

### Video parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--video` | Required | Local path or URL to the video |
| `--video-output` | `data/test_videos` | Where to save a downloaded input video |
| `--weights` | `models/best.pt` | Path to model weights |
| `--imgsz` | `640` | Inference image size |
| `--conf` | `0.25` | Confidence threshold (0.0 – 1.0) |
| `--save` | `data/predicted_videos` | Where to save the output video |
| `--output-name` | `output.mp4` | Output filename |
| `--ocr` |enable OCR plate reading |

### Output
- Without `--ocr`: label shows track ID + confidence e.g. `ID:3 0.91`
- With `--ocr`: label shows plate text + confidence e.g. `ABC 123 0.91`

---

## Model Performance (best.pt)

### Metrics

| Metric | Value |
|--------|-------|
| mAP@50 | 0.950 |
| mAP@50-95 | 0.682 |
| Precision | 0.945 |
| Recall | 0.928 |

### Model Info

| Property | Value |
|----------|-------|
| Parameters | 2,590,035 |
| GFLOPs | 6.441 |
| Inference Speed (PyTorch) | 9.573 ms |

### Final Losses

| Loss | Train | Val |
|------|-------|-----|
| Box Loss | 0.919 | 1.121 |
| Class Loss | 0.395 | 0.412 |
| DFL Loss | 1.020 | 1.055 |