# yolo_world_detect.py
from pathlib import Path
from typing import List

import cv2 as cv
from ultralytics import YOLO


def load_yolo_world(
    model_path: str | Path,
    prompts: List[str],
    device: str = "cpu",  # "0" for GPU if you have CUDA
):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")
    # model = YOLO(model_path, device=device)
    model = YOLO(str(model_path))
    model.set_classes(prompts)  # this is your "vocabulary"
    return model

def run_yolo_world_on_image(
    image_path: str | Path,
    prompts: List[str],
    model_path: str | Path,
    conf: float = 0.25,
    imgsz: int = 640,
    iou: float = 0.7,
    device: str = "cpu",
):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found at: {image_path}")
    
    img = cv.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    model = load_yolo_world(model_path, prompts, device=device)

    # Ultralytics returns a list of Results objects
    results = model.predict(
        source=str(image_path),
        conf=conf,
        imgsz=imgsz,
        iou=iou,
        device=device,
        verbose=False,
    )

    if not results:
        raise RuntimeError("No results returned by YOLO model.")

    result = results[0]

    # Original image (BGR)
    img = result.orig_img.copy()

    # Boxes: xyxy format
    boxes_xyxy = result.boxes.xyxy.cpu().numpy()  # (N, 4)
    scores = result.boxes.conf.cpu().numpy()      # (N,)
    class_ids = result.boxes.cls.cpu().numpy().astype(int)  # (N,)

    # Class names (dict: id -> name)
    names = result.names

    return img, boxes_xyxy, scores, class_ids, names

def draw_results(
    img,
    boxes,
    scores,
    class_ids,
    names,
    out_path: str | Path,
):
    for box, score, class_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = [int(v) for v in box]
        label = names.get(int(class_id), str(class_id))
        text = f"{label}: {score:.2f}"

        cv.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv.putText(
            img,
            text,
            (x1, max(y1 - 10, 0)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(out_path), img)
    print(f"Saved YOLO-World detections to {out_path}")

if __name__ == "__main__":
    model_path = "models/yolov8s-worldv2.pt"
    img_path = "screenshots/webpage-test.png"
    out_path = "screenshots/webpage-test_yoloworld.png"

    chrome_icon_desc = "small round colorful browser icon, blue dot in the middle, with red, yellow, and green curved shapes around it"
    safari_icon_desc = "simple blue compass icon with a white background and a red needle pointing northeast"
    mail_icon_desc = "blue envelope icon with a white background, symbolizing email"
    calendar_icon_desc = "white square icon with a red top border and the number 17 in black, representing a calendar"
    numbers_icon_desc = "green square icon with white bars of varying heights, representing a bar chart"
    settings_icon_desc = "gray gear icon with multiple teeth, symbolizing settings or configuration"


    # Again, you define the vocabulary as words/phrases:
    prompts = [
        "Chrome logo",
        "search bar",
        "dock",
        "folder icon",
        "Safari logo",
        "menu bar",
        "calendar icon",
        "trash icon",
        "apple logo",
        "Google", 
        "Google logo",
        "Sign in button",
        "Sign In",
        "The letter G in Google logo",
        "The letter G",
        "dog",
        "cat",
        "A blue uppercase letter G"
    ]

    img, boxes, scores, class_ids, names = run_yolo_world_on_image(
        img_path,
        prompts,
        model_path,
        imgsz=1280,   # or even 1600 if you can afford the compute
        conf=0.1,      # lower threshold to catch weaker detections
        iou=0.7,
        device="cpu",  # or "0" for GPU
    )

    print("Detections:")
    for box, score, class_id in zip(boxes, scores, class_ids):
        label = names.get(int(class_id), str(class_id))
        print(f"  {label} | score={score:.3f} | box={box.tolist()}")

    draw_results(img, boxes, scores, class_ids, names, out_path)