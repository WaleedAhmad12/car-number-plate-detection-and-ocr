import os
import cv2
import torch
import gdown

WeightsGdriveIDs = {
    "yolo11n.pt": "1cjris_0oi7Q2dOUzywskPupeGmihbau4"
} 

WeightsPredictGdriveIDs = {
    "best.pt": "1NZWR1O-HGgWswTAY9qZ3kuDG2YqyD7yG"
}

def dataset_download():
    from roboflow import Roboflow

    print("dataset_download_started")
    rf = Roboflow(api_key="nKR7maxkLCNkzO6PCUa0")
    project = rf.workspace("roboflow-universe-projects").project("license-plate-recognition-rxg4e")
    version = project.version(13)
    dataset = version.download("yolov11")
    print("Dataset downloaded to:", dataset.location)

    yaml_path = os.path.join(dataset.location, "data.yaml")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(
            f"[dataset] data.yaml not found at: {yaml_path}\n"
            f"Contents: {os.listdir(dataset.location)}"
        )

    print(f"[dataset] data.yaml found at: {yaml_path}")
    return yaml_path


def weights_biases_login(wandb_api_key: str):
    import wandb
    wandb.login(key=wandb_api_key)
    print("Weights and biases logged in.")


def device_check(device: str):
    print(f"[device] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[device] GPU: {torch.cuda.get_device_name(0)}")
    elif device == "cuda":
        print("[device] WARNING: CUDA requested but not available – falling back to CPU.")
        return "cpu"
    return device


 
def weights_check(weights_path: str):
    if os.path.exists(weights_path):
        print(f"[weights] Found locally: {weights_path}")
        return weights_path
 
    filename = os.path.basename(weights_path)
    file_id  = WeightsGdriveIDs.get(filename)
 
    if file_id is None:
        raise FileNotFoundError(
            f"Training weights '{filename}' not found locally and no GDrive ID is registered.\n"
            f"Registered: {list(WeightsGdriveIDs.keys())}"
        )
 
    os.makedirs(os.path.dirname(weights_path) or ".", exist_ok=True)
    print(f"[weights] '{filename}' not found — downloading from Google Drive...")
    gdown.download(id=file_id, output=weights_path, quiet=False)
    print(f"[weights] Downloaded to: {weights_path}")
    return weights_path



def get_model(weights_path: str):
    if os.path.exists(weights_path):
        print(f"Weights found at {weights_path}.")
        return weights_path

    filename = os.path.basename(weights_path)
    file_id = WeightsPredictGdriveIDs.get(filename) or WeightsGdriveIDs.get(filename)

    if file_id is None:
        raise FileNotFoundError(f"Model '{filename}' not found locally and no GDrive ID available.")

    os.makedirs(os.path.dirname(weights_path) or ".", exist_ok=True)
    print(f"Downloading {filename} from Google Drive...")
    gdown.download(id=file_id, output=weights_path, quiet=False)
    print(f"Weights downloaded to: {weights_path}")
    return weights_path



def download_image(image_source: str, output_dir: str):
    from datetime import datetime
    import requests

    if image_source.startswith("http://") or image_source.startswith("https://"):
        print(f"Downloading image from URL: {image_source}")
        response = requests.get(image_source)
        response.raise_for_status()

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%H%M%S")
        output_path = os.path.join(output_dir, f"input_{timestamp}.jpg")

        with open(output_path, "wb") as f:
            f.write(response.content)
        print(f"Image saved to: {output_path}")
        return output_path

    if not os.path.exists(image_source):
        raise FileNotFoundError(f"Local image not found: {image_source}")

    print(f"Using local image: {image_source}")
    return image_source


def download_video(video_source: str, output_dir: str):
    from datetime import datetime
    import requests

    if video_source.startswith("http://") or video_source.startswith("https://"):
        print(f"Downloading video from URL: {video_source}")
        response = requests.get(video_source, stream=True)
        response.raise_for_status()

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%H%M%S")
        output_path = os.path.join(output_dir, f"input_{timestamp}.mp4")

        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Video saved to: {output_path}")
        return output_path

    if not os.path.exists(video_source):
        raise FileNotFoundError(f"Local video not found: {video_source}")

    print(f"Using local video: {video_source}")
    return video_source


_ocr_reader = None

def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        print("Loading OCR reader...")
        _ocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
    return _ocr_reader


def read_plate_text(frame, x1, y1, x2, y2):
    plate_crop = frame[y1:y2, x1:x2]
    if plate_crop.size == 0:
        return ""

    plate_crop = cv2.resize(plate_crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    reader = get_ocr_reader()
    text = reader.readtext(binary, detail=0)
    return ' '.join(text).upper().strip()


def draw(frame, result, use_ocr: bool = False):
   
    ids = result.boxes.id  # None during plain detection

    for i, (box, cls, conf) in enumerate(zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf)):
        x1, y1, x2, y2 = map(int, box)

        if use_ocr:
            plate_text = read_plate_text(frame, x1, y1, x2, y2)
            label = f"{plate_text} {conf:.2f}" if plate_text else f"{result.names[int(cls)]} {conf:.2f}"
        else:
            track_id = int(ids[i]) if ids is not None else None
            label = f"ID:{track_id} {conf:.2f}" if track_id is not None else f"{result.names[int(cls)]} {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 10)

    return frame



def run_image_prediction(model_path: str, image_path: str, imgsz: int, conf: float, save_dir: str, use_ocr: bool = False):
    from datetime import datetime
    from ultralytics import YOLO

    model = YOLO(model_path)
    results = model(image_path, imgsz=imgsz, conf=conf)

    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%H%M%S")

    frame = cv2.imread(image_path)

    for i, result in enumerate(results):
        annotated = draw(frame.copy(), result, use_ocr=use_ocr)
        output_path = os.path.join(save_dir, f"predicted_{timestamp}_{i}.jpg")
        cv2.imwrite(output_path, annotated)
        print(f"Saved prediction to: {output_path}")

    return results


def run_video_prediction(model_path: str, video_path: str, imgsz: int, conf: float, output_path: str, use_ocr: bool = False):
    from ultralytics import YOLO

    print("Loading model...")
    model = YOLO(model_path)

    if use_ocr:
        get_ocr_reader()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if writer is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        result = model.track(frame, imgsz=imgsz, conf=conf, persist=True, iou=0.5)[0]
        print(f"Tracked {len(result.boxes)} plates in current frame")

        annotated = draw(frame, result, use_ocr=use_ocr)
        writer.write(annotated)

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Video saved to: {output_path}")
    else:
        print("Warning: no frames were read from the video.")