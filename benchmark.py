"""Compare two pretrained object detectors and measure center-square crop loss."""

import argparse
import csv
import json
import os
import platform
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import PIL
import torch
import torchvision
from PIL import Image, ImageOps
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    SSD300_VGG16_Weights,
    fasterrcnn_resnet50_fpn,
    ssd300_vgg16,
)


MODELS = (
    ("Faster R-CNN", fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.COCO_V1),
    ("SSD300", ssd300_vgg16, SSD300_VGG16_Weights.COCO_V1),
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_references(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    classes = {item["id"]: item["name"] for item in data["categories"]}
    images = {item["file_name"]: item for item in data["images"]}
    boxes = defaultdict(list)
    supported = set(MODELS[0][2].meta["categories"]) - {"N/A", "__background__"}
    for item in data["annotations"]:
        x, y, width, height = item["bbox"]
        label = classes[item["category_id"]]
        if width > 0 and height > 0 and label in supported:
            boxes[item["image_id"]].append({
                "id": item["id"], "label": label,
                "box": (x, y, x + width, y + height),
                "crowd": bool(item.get("iscrowd", 0)),
                "ignore": bool(item.get("ignore", 0)),
            })
    return images, boxes


def overlap(prediction, reference, crowd=False):
    x1, y1, x2, y2 = prediction
    a1, b1, a2, b2 = reference
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    predicted_area = (x2 - x1) * (y2 - y1)
    denominator = predicted_area if crowd else predicted_area + (a2 - a1) * (b2 - b1) - intersection
    return intersection / denominator if denominator > 0 else 0.0


def match_predictions(predictions, references):
    eligible = [item for item in references if not (item["crowd"] or item["ignore"])]
    ignored = [item for item in references if item["crowd"] or item["ignore"]]
    matched = set()
    for prediction in predictions:  # Already sorted from highest to lowest confidence.
        candidates = [
            (overlap(prediction["box"], item["box"]), item["id"])
            for item in eligible if item["label"] == prediction["label"] and item["id"] not in matched
        ]
        score, reference_id = max(candidates, default=(0.0, None))
        if score >= 0.50:
            matched.add(reference_id)
            prediction.update(match_status="correct", annotation_id=reference_id)
        elif any(item["label"] == prediction["label"] and
                 overlap(prediction["box"], item["box"], item["crowd"]) >= 0.50 for item in ignored):
            prediction["match_status"] = "ignored"
        else:
            prediction["match_status"] = "false"
    counts = Counter(item["match_status"] for item in predictions)
    return {"correct": counts["correct"], "false": counts["false"],
            "missed": len(eligible) - len(matched), "ignored": counts["ignored"]}


def crop_measurement(image, reference):
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    square = image.crop((left, top, left + side, top + side))
    removed = 100 * (width * height - square.width * square.height) / (width * height)
    expected = None
    if reference is not None:
        expected = 100 * (1 - min(reference["width"], reference["height"]) /
                          max(reference["width"], reference["height"]))
        if image.size != (reference["width"], reference["height"]) or abs(removed - expected) > 1e-9:
            raise ValueError(f"Image dimensions disagree with the annotations for {reference['file_name']}")
    return {"width_px": width, "height_px": height, "square_side_px": square.width,
            "cropped_away_pct": removed, "reference_crop_pct": expected}


def benchmark(options):
    paths = sorted(path for path in options.images.iterdir()
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images in {options.images}")
    images, references = load_references(options.annotations) if options.annotations else ({}, {})
    if options.annotations:
        missing = [path.name for path in paths if path.name not in images]
        if missing:
            raise ValueError(f"Missing annotation image entries for {', '.join(missing)}")
    device = torch.device(options.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or install a compatible CUDA build.")
    torch.set_num_threads(options.threads)
    if options.weights_cache:
        torch.hub.set_dir(str(options.weights_cache))

    print(f"Loading two pretrained models on {device}", flush=True)
    runners = [(name, builder(weights=weights).to(device).eval(), weights.transforms(),
                weights.meta["categories"]) for name, builder, weights in MODELS]
    timing_rows, detection_rows, summary_rows, crop_rows = [], [], [], []
    with torch.inference_mode():
        for image_index, path in enumerate(paths):
            reference = images.get(path.name)
            key = {"image": path.name, "image_id": reference["id"] if reference else None}
            with Image.open(path) as source:
                # Annotated boxes are in raw image coordinates. Orient other images as displayed.
                image = (source if reference else ImageOps.exif_transpose(source)).convert("RGB")
            crop_rows.append(key | crop_measurement(image, reference))
            traversal = runners if image_index % 2 == 0 else runners[::-1]
            for name, model, transform, categories in traversal:
                model_key = key | {"model": name}

                def infer():
                    prediction = model([transform(image).to(device)])[0]
                    keep = prediction["scores"] >= options.confidence
                    return {field: values[keep].cpu() for field, values in prediction.items()}

                for _ in range(options.warmup):
                    infer()
                elapsed = []
                for trial in range(1, options.runs + 1):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    start = perf_counter()
                    output = infer()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    milliseconds = (perf_counter() - start) * 1000
                    elapsed.append(milliseconds)
                    timing_rows.append(model_key | {"trial": trial, "elapsed_ms": milliseconds})

                predictions = sorted([
                    {"label": categories[label], "confidence": score, "box": box,
                     "match_status": None, "annotation_id": None}
                    for label, score, box in zip(output["labels"].tolist(), output["scores"].tolist(),
                                                 output["boxes"].tolist())
                ], key=lambda item: -item["confidence"])
                counts = (match_predictions(predictions, references.get(reference["id"], [])) if reference
                          else dict.fromkeys(("correct", "false", "missed", "ignored")))
                for item in predictions:
                    x1, y1, x2, y2 = item["box"]
                    detection_rows.append(model_key | {field: item[field] for field in (
                        "label", "confidence", "match_status", "annotation_id")} |
                        {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2})
                labels = Counter(item["label"] for item in predictions)
                summary_rows.append(model_key | counts | {
                    "median_ms": median(elapsed), "detected_total": len(predictions),
                    "labels_and_counts": ", ".join(f"{label} ({count})" for label, count in sorted(labels.items())),
                    "min_confidence": predictions[-1]["confidence"] if predictions else None,
                    "max_confidence": predictions[0]["confidence"] if predictions else None,
                })
                print(f"{path.name} | {name} | {median(elapsed):.1f} ms | {len(predictions)} detections", flush=True)

    options.out.mkdir(parents=True, exist_ok=True)
    common = ["image", "image_id", "model"]
    order = {name: index for index, (name, *_) in enumerate(MODELS)}
    for rows in (timing_rows, summary_rows, detection_rows):
        rows.sort(key=lambda row: (row["image"], order[row["model"]]))
    write_csv(options.out / "timings.csv", common + ["trial", "elapsed_ms"], timing_rows)
    write_csv(options.out / "detections.csv", common + ["label", "confidence", "x_min", "y_min", "x_max",
                                                       "y_max", "match_status", "annotation_id"], detection_rows)
    write_csv(options.out / "comparison.csv", common + ["median_ms", "detected_total", "labels_and_counts",
                "min_confidence", "max_confidence", "correct", "false", "missed", "ignored"], summary_rows)
    write_csv(options.out / "crops.csv", ["image", "image_id", "width_px", "height_px", "square_side_px",
                                        "cropped_away_pct", "reference_crop_pct"], crop_rows)
    cpu = platform.processor()
    try:
        if platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        elif Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    metadata = {
        "device": str(device), "cpu": cpu, "logical_cpus": os.cpu_count(), "inference_threads": options.threads,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "pillow": PIL.__version__, "measured_runs": options.runs,
        "warmup_runs_per_image_and_model": options.warmup, "confidence_cutoff": options.confidence,
        "match_iou_cutoff": 0.50, "image_count": len(paths), "batch_size": 1,
        "weights": {name: weights.url for name, _, weights in MODELS},
    }
    (options.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path, help="Folder of input images")
    parser.add_argument("--annotations", type=Path, help="Optional COCO-format instance annotation JSON")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Folder for the result files")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="Number of CPU inference threads")
    parser.add_argument("--runs", type=int, default=10, help="Timed trials per image and model")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed trials per image and model")
    parser.add_argument("--confidence", type=float, default=0.50)
    parser.add_argument("--weights-cache", type=Path, help="Optional Torch Hub cache directory")
    options = parser.parse_args()
    if min(options.runs, options.warmup, options.threads) < 1 or not 0 <= options.confidence <= 1:
        parser.error("Runs, warmup and threads must be positive and confidence must be between 0 and 1.")
    if not options.images.is_dir():
        parser.error(f"Image folder does not exist: {options.images}")
    try:
        benchmark(options)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
