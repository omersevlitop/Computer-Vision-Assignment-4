from pathlib import Path
import time
import csv
import shutil

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO


# =========================
# PATHS
# =========================
BASE_DIR = Path(r"D:\Computer Vision Assignment 4")

DATASET_DIR = BASE_DIR / "Dataset" / "detection"
OUTPUT_DIR = BASE_DIR / "outputs" / "task5_detection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_DIR = DATASET_DIR / "test_images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# SETTINGS
# =========================
NUM_IMAGES = 20
CONF_THRESHOLD = 0.25
MODEL_NAME = "yolov8n.pt"


# =========================
# DATASET PREPARATION
# =========================
def prepare_coco128_images():
    """
    Downloads COCO128 automatically using Ultralytics if no images exist.
    Then copies first 20 images into Dataset/detection/test_images.
    """
    existing_images = list(IMAGE_DIR.glob("*.jpg")) + list(IMAGE_DIR.glob("*.png")) + list(IMAGE_DIR.glob("*.jpeg"))

    if len(existing_images) >= NUM_IMAGES:
        print(f"Found {len(existing_images)} existing images in {IMAGE_DIR}")
        return sorted(existing_images)[:NUM_IMAGES]

    print("No sufficient detection images found.")
    print("Downloading COCO128 sample dataset automatically...")

    # YOLO can download dataset when using coco128.yaml
    model = YOLO(MODEL_NAME)
    model.val(data="coco128.yaml", imgsz=640, batch=1, verbose=False)

    # Search for downloaded coco128 images
    possible_dirs = [
        Path.home() / "datasets" / "coco128" / "images" / "train2017",
        Path("datasets") / "coco128" / "images" / "train2017",
        BASE_DIR / "datasets" / "coco128" / "images" / "train2017",
    ]

    source_images = []

    for d in possible_dirs:
        if d.exists():
            source_images = sorted(list(d.glob("*.jpg")))
            if len(source_images) > 0:
                break

    if len(source_images) == 0:
        raise RuntimeError(
            "COCO128 images could not be found automatically. "
            "Please manually place at least 20 images into Dataset/detection/test_images."
        )

    selected = source_images[:NUM_IMAGES]

    for i, img_path in enumerate(selected):
        target_path = IMAGE_DIR / f"detection_image_{i+1:02d}{img_path.suffix}"
        shutil.copy(img_path, target_path)

    return sorted(list(IMAGE_DIR.glob("*.jpg")))[:NUM_IMAGES]


# =========================
# VISUALIZATION
# =========================
def create_detection_grid(image_paths, save_path):
    selected = image_paths[:8]

    plt.figure(figsize=(16, 8))

    for i, img_path in enumerate(selected):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(2, 4, i + 1)
        plt.imshow(img)
        plt.title(img_path.name, fontsize=8)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# =========================
# MAIN
# =========================
def main():
    start_time = time.time()

    image_paths = prepare_coco128_images()

    print(f"Using {len(image_paths)} images for detection.")

    model = YOLO(MODEL_NAME)

    detection_records = []
    class_counts = {}
    confidence_values = []

    annotated_dir = OUTPUT_DIR / "annotated_images"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    create_detection_grid(
        image_paths,
        OUTPUT_DIR / "task5_detection_input_grid.png"
    )

    for idx, img_path in enumerate(image_paths, start=1):
        print(f"Processing {idx}/{len(image_paths)}: {img_path.name}")

        results = model.predict(
            source=str(img_path),
            conf=CONF_THRESHOLD,
            imgsz=640,
            verbose=False
        )

        result = results[0]

        annotated = result.plot()
        annotated_path = annotated_dir / f"{img_path.stem}_detected.jpg"
        cv2.imwrite(str(annotated_path), annotated)

        boxes = result.boxes

        num_detections = 0

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0].item())
                cls_name = model.names[cls_id]
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy()

                num_detections += 1
                confidence_values.append(conf)

                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

                detection_records.append({
                    "image": img_path.name,
                    "class": cls_name,
                    "confidence": conf,
                    "x1": float(xyxy[0]),
                    "y1": float(xyxy[1]),
                    "x2": float(xyxy[2]),
                    "y2": float(xyxy[3]),
                })

        else:
            detection_records.append({
                "image": img_path.name,
                "class": "no_detection",
                "confidence": 0.0,
                "x1": 0.0,
                "y1": 0.0,
                "x2": 0.0,
                "y2": 0.0,
            })

        print(f"  Detections: {num_detections}")

    # =========================
    # SAVE CSV
    # =========================
    csv_path = OUTPUT_DIR / "task5_detection_results.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["image", "class", "confidence", "x1", "y1", "x2", "y2"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        writer.writeheader()
        for row in detection_records:
            writer.writerow(row)

    # =========================
    # CLASS DISTRIBUTION PLOT
    # =========================
    if len(class_counts) > 0:
        sorted_items = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
        classes = [x[0] for x in sorted_items]
        counts = [x[1] for x in sorted_items]

        plt.figure(figsize=(12, 6))
        plt.bar(classes, counts)
        plt.xticks(rotation=45, ha="right")
        plt.xlabel("Detected Class")
        plt.ylabel("Count")
        plt.title("Task 5 - YOLO Detection Class Distribution")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "task5_detection_class_distribution.png", dpi=200)
        plt.close()

    # =========================
    # CREATE SUMMARY GRID OF RESULTS
    # =========================
    annotated_images = sorted(list(annotated_dir.glob("*.jpg")))[:8]

    plt.figure(figsize=(16, 8))

    for i, img_path in enumerate(annotated_images):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(2, 4, i + 1)
        plt.imshow(img)
        plt.title(img_path.name, fontsize=8)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "task5_detection_output_grid.png", dpi=200)
    plt.close()

    # =========================
    # SUMMARY TXT
    # =========================
    total_detections = sum(class_counts.values())
    avg_conf = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
    max_conf = max(confidence_values) if confidence_values else 0.0
    min_conf = min(confidence_values) if confidence_values else 0.0

    summary_path = OUTPUT_DIR / "task5_detection_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Task 5 - Object Detection with Pretrained YOLOv8n\n")
        f.write("=" * 70 + "\n\n")

        f.write("Model:\n")
        f.write("- YOLOv8n pretrained model\n")
        f.write("- Pretrained on COCO dataset\n")
        f.write("- Used for evaluation only, no fine-tuning applied\n\n")

        f.write("Dataset:\n")
        f.write(f"- Number of test images: {len(image_paths)}\n")
        f.write("- Source: COCO128 sample images\n\n")

        f.write("Detection Configuration:\n")
        f.write(f"- Confidence threshold: {CONF_THRESHOLD}\n")
        f.write("- Image size: 640\n\n")

        f.write("Overall Results:\n")
        f.write(f"- Total detections: {total_detections}\n")
        f.write(f"- Average confidence: {avg_conf:.4f}\n")
        f.write(f"- Minimum confidence: {min_conf:.4f}\n")
        f.write(f"- Maximum confidence: {max_conf:.4f}\n")
        f.write(f"- Runtime: {time.time() - start_time:.2f} seconds\n\n")

        f.write("Detected Class Counts:\n")
        for cls_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
            f.write(f"- {cls_name}: {count}\n")

        f.write("\nQualitative Notes:\n")
        f.write("- Correct detections generally occur for large and clearly visible objects.\n")
        f.write("- Small, partially occluded, or visually ambiguous objects may be missed.\n")
        f.write("- Localization errors may occur when object boundaries are unclear.\n")
        f.write("- False positives can appear in cluttered regions or visually similar background patterns.\n")

    print("\nTask 5 completed successfully.")
    print("Outputs saved to:", OUTPUT_DIR)
    print("Summary file:", summary_path)
    print("CSV file:", csv_path)


if __name__ == "__main__":
    main()