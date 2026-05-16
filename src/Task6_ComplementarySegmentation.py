import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

import torch
from PIL import Image

import torchvision.transforms as transforms
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights


# =========================
# PATHS
# =========================
BASE_DIR = Path(r"D:\Computer Vision Assignment 4")

DETECTION_IMAGE_DIR = BASE_DIR / "Dataset" / "detection" / "test_images"
OUTPUT_DIR = BASE_DIR / "outputs" / "task6_segmentation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEGMENTED_DIR = OUTPUT_DIR / "segmented_images"
SEGMENTED_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# SETTINGS
# =========================
NUM_IMAGES = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "dining table", "dog", "horse", "motorbike", "person",
    "potted plant", "sheep", "sofa", "train", "tv/monitor"
]


# =========================
# HELPERS
# =========================
def get_image_paths():
    image_paths = []

    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_paths.extend(DETECTION_IMAGE_DIR.glob(ext))

    image_paths = sorted(set(image_paths))

    if len(image_paths) < NUM_IMAGES:
        raise RuntimeError(
            f"At least {NUM_IMAGES} images are required in {DETECTION_IMAGE_DIR}. "
            f"Found: {len(image_paths)}"
        )

    selected = image_paths[:NUM_IMAGES]
    return selected


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((520, 520)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    tensor = transform(image).unsqueeze(0)
    return image, tensor


def create_color_mask(mask):
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(21, 3), dtype=np.uint8)

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id in range(21):
        color_mask[mask == class_id] = colors[class_id]

    return color_mask


def overlay_mask(original_rgb, color_mask, alpha=0.45):
    original_resized = cv2.resize(
        original_rgb,
        (color_mask.shape[1], color_mask.shape[0])
    )

    overlay = cv2.addWeighted(
        original_resized,
        1 - alpha,
        color_mask,
        alpha,
        0
    )

    return overlay


def save_comparison(original_rgb, color_mask, overlay, save_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(title, fontsize=14)

    axes[0].imshow(original_rgb)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(color_mask)
    axes[1].set_title("Predicted Mask")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def create_summary_grid(image_paths, save_path):
    selected = image_paths[:6]

    plt.figure(figsize=(15, 8))

    for i, img_path in enumerate(selected):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(2, 3, i + 1)
        plt.imshow(img)
        plt.title(img_path.name, fontsize=8)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def clear_old_segmented_outputs():
    for file_path in SEGMENTED_DIR.glob("*"):
        if file_path.is_file():
            file_path.unlink()


# =========================
# MAIN
# =========================
def main():
    start_time = time.time()

    print("Using device:", DEVICE)

    clear_old_segmented_outputs()

    image_paths = get_image_paths()

    print("Selected images:")
    for img_path in image_paths:
        print("-", img_path.name)

    create_summary_grid(
        image_paths,
        OUTPUT_DIR / "task6_segmentation_input_grid.png"
    )

    print("\nLoading pretrained DeepLabV3-ResNet50 model...")
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    model = deeplabv3_resnet50(weights=weights)
    model = model.to(DEVICE)
    model.eval()

    summary_lines = []
    summary_lines.append("Task 6 - Complementary Pretrained Semantic Segmentation")
    summary_lines.append("=" * 70)
    summary_lines.append("")
    summary_lines.append("Model:")
    summary_lines.append("- DeepLabV3-ResNet50 pretrained model")
    summary_lines.append("- Pretrained on semantic segmentation dataset")
    summary_lines.append("- Used for inference only, no fine-tuning applied")
    summary_lines.append("")
    summary_lines.append("Dataset:")
    summary_lines.append(f"- Number of test images: {len(image_paths)}")
    summary_lines.append("- Source: Detection test image subset")
    summary_lines.append("- Selection method: First 10 unique images sorted by filename")
    summary_lines.append("")
    summary_lines.append("Results:")
    summary_lines.append("")

    class_total_counts = {}

    for idx, img_path in enumerate(image_paths, start=1):
        print(f"Processing {idx}/{len(image_paths)}: {img_path.name}")

        original_pil, input_tensor = preprocess_image(img_path)
        input_tensor = input_tensor.to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)["out"][0]

        predicted_mask = torch.argmax(output, dim=0).cpu().numpy().astype(np.uint8)

        original_rgb = np.array(original_pil)
        original_rgb_resized = cv2.resize(original_rgb, (520, 520))

        color_mask = create_color_mask(predicted_mask)
        overlay = overlay_mask(original_rgb_resized, color_mask, alpha=0.45)

        unique_classes = np.unique(predicted_mask)
        detected_classes = [
            VOC_CLASSES[c]
            for c in unique_classes
            if c < len(VOC_CLASSES)
        ]

        for c in unique_classes:
            if c < len(VOC_CLASSES):
                class_name = VOC_CLASSES[c]
                class_total_counts[class_name] = class_total_counts.get(class_name, 0) + 1

        comparison_path = SEGMENTED_DIR / f"{img_path.stem}_segmentation_comparison.png"

        save_comparison(
            original_rgb_resized,
            color_mask,
            overlay,
            comparison_path,
            title=f"Segmentation Result - {img_path.name}"
        )

        summary_lines.append(f"Image: {img_path.name}")
        summary_lines.append(f"  Predicted classes: {', '.join(detected_classes)}")
        summary_lines.append("-" * 70)

    comparison_images = sorted(list(SEGMENTED_DIR.glob("*_segmentation_comparison.png")))[:6]

    plt.figure(figsize=(15, 10))

    for i, img_path in enumerate(comparison_images):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(2, 3, i + 1)
        plt.imshow(img)
        plt.title(img_path.name, fontsize=7)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "task6_segmentation_output_grid.png", dpi=200)
    plt.close()

    if len(class_total_counts) > 0:
        sorted_items = sorted(
            class_total_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )

        classes = [x[0] for x in sorted_items]
        counts = [x[1] for x in sorted_items]

        plt.figure(figsize=(10, 5))
        plt.bar(classes, counts)
        plt.xticks(rotation=45, ha="right")
        plt.xlabel("Predicted Class")
        plt.ylabel("Image Count")
        plt.title("Task 6 - Predicted Segmentation Class Distribution")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "task6_segmentation_class_distribution.png", dpi=200)
        plt.close()

    summary_lines.append("")
    summary_lines.append("Overall Class Occurrence:")

    for cls_name, count in sorted(
        class_total_counts.items(),
        key=lambda x: x[1],
        reverse=True
    ):
        summary_lines.append(f"- {cls_name}: {count}")

    summary_lines.append("")
    summary_lines.append("Qualitative Notes:")
    summary_lines.append("- Large and clearly visible objects are segmented more consistently.")
    summary_lines.append("- Boundaries may be inaccurate around small or occluded objects.")
    summary_lines.append("- Background regions are usually dominant in natural images.")
    summary_lines.append("- Since no fine-tuning was applied, results depend on pretrained model generalization.")
    summary_lines.append(f"- Runtime: {time.time() - start_time:.2f} seconds")

    summary_path = OUTPUT_DIR / "task6_segmentation_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as f:
        for line in summary_lines:
            f.write(line + "\n")

    print("\nTask 6 completed successfully.")
    print("Outputs saved to:", OUTPUT_DIR)
    print("Summary file:", summary_path)


if __name__ == "__main__":
    main()