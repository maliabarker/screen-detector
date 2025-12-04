# owlvit_detect.py
from pathlib import Path
from typing import List

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

MODEL_ID = "google/owlvit-base-patch32"  # solid, not too huge

def load_model():
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)
    return processor, model

def run_owlvit_on_image(
    image_path: str | Path,
    queries: List[str],
    threshold: float = 0.1,
):
    image_path = Path(image_path)
    image = Image.open(image_path).convert("RGB")

    processor, model = load_model()

    inputs = processor(
        text=queries,
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]])  # (height, width)
    results = processor.post_process_object_detection(
        outputs=outputs,
        threshold=threshold,
        target_sizes=target_sizes
    )[0]

    # results: dict with 'scores', 'labels', 'boxes'
    return image, results, queries

def draw_results(image: Image.Image, results, queries, out_path: str | Path):
    draw = ImageDraw.Draw(image)
    # You can try to load a nicer font if you want
    font = None

    scores = results["scores"]
    labels = results["labels"]
    boxes = results["boxes"]

    for score, label_idx, box in zip(scores, labels, boxes):
        score = float(score)
        label_idx = int(label_idx)
        label_text = queries[label_idx]

        x0, y0, x1, y1 = box.tolist()
        draw.rectangle([x0, y0, x1, y1], outline="red", width=3)
        text = f"{label_text}: {score:.2f}"
        draw.text((x0 + 4, y0 + 4), text, fill="red", font=font)

    image.save(out_path)
    print(f"Saved OWL-ViT detections to {out_path}")

if __name__ == "__main__":
    # Example text queries
    # queries = [
    #     "Chrome logo",
    #     "search bar",
    #     "dock",
    #     "folder icon",
    #     "Safari logo",
    #     "menu bar",
    #     "calendar icon",
    #     "trash icon",
    #     "apple logo"
    # ]
    queries = [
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
        "cat"
    ]

    img_path = "screenshots/webpage-test.png"   # or "screenshots/webpage.png"
    out_path = "screenshots/webpage-test_owlvit.png"

    image, results, queries = run_owlvit_on_image(img_path, queries)
    print("Detections:")
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        print(
            f"  {queries[int(label)]} | score={float(score):.3f} | box={box.tolist()}"
        )

    draw_results(image, results, queries, out_path)
