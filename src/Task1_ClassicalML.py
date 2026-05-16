import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import torchvision
import torchvision.transforms as transforms


# =========================
# PATHS
# =========================
BASE_DIR = Path(r"D:\Computer Vision Assignment 4")
DATASET_DIR = BASE_DIR / "Dataset" / "classification"
OUTPUT_DIR = BASE_DIR / "outputs" / "task1_classical_ml"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# SETTINGS
# =========================
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

TRAIN_SAMPLES = 5000
TEST_SAMPLES = 1000
RANDOM_SEED = 42


# =========================
# FEATURE EXTRACTION
# =========================
def extract_color_histogram(image, bins=8):
    """
    Extract normalized RGB color histogram.
    image shape: H x W x C, RGB format, uint8
    """
    hist_features = []

    for channel in range(3):
        hist = cv2.calcHist(
            [image],
            [channel],
            None,
            [bins],
            [0, 256]
        )
        hist = cv2.normalize(hist, hist).flatten()
        hist_features.extend(hist)

    return np.array(hist_features, dtype=np.float32)


def extract_hog_features(image):
    """
    Extract HOG features from grayscale image.
    image shape: H x W x C, RGB format
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return features.astype(np.float32)


def extract_combined_features(image):
    """
    Combine HOG texture/shape features and color histogram features.
    """
    hog_feat = extract_hog_features(image)
    color_feat = extract_color_histogram(image, bins=8)
    return np.concatenate([hog_feat, color_feat])


def extract_features_from_dataset(images):
    features = []

    for idx, img in enumerate(images):
        feat = extract_combined_features(img)
        features.append(feat)

        if (idx + 1) % 500 == 0:
            print(f"Extracted features from {idx + 1}/{len(images)} images")

    return np.array(features, dtype=np.float32)


# =========================
# DATA LOADING
# =========================
def load_cifar10_subset():
    transform = transforms.ToTensor()

    train_dataset = torchvision.datasets.CIFAR10(
        root=str(DATASET_DIR),
        train=True,
        download=True,
        transform=None
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=str(DATASET_DIR),
        train=False,
        download=True,
        transform=None
    )

    rng = np.random.default_rng(RANDOM_SEED)

    train_indices = rng.choice(len(train_dataset), TRAIN_SAMPLES, replace=False)
    test_indices = rng.choice(len(test_dataset), TEST_SAMPLES, replace=False)

    x_train = []
    y_train = []

    for idx in train_indices:
        img, label = train_dataset[idx]
        x_train.append(np.array(img))
        y_train.append(label)

    x_test = []
    y_test = []

    for idx in test_indices:
        img, label = test_dataset[idx]
        x_test.append(np.array(img))
        y_test.append(label)

    return (
        np.array(x_train),
        np.array(y_train),
        np.array(x_test),
        np.array(y_test)
    )


def save_sample_grid(images, labels, save_path, rows=4, cols=5):
    plt.figure(figsize=(12, 8))

    for i in range(rows * cols):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(images[i])
        plt.title(CLASS_NAMES[labels[i]], fontsize=9)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# =========================
# MAIN
# =========================
def main():
    start_time = time.time()

    print("Loading CIFAR-10 subset...")
    x_train, y_train, x_test, y_test = load_cifar10_subset()

    print("Train shape:", x_train.shape)
    print("Test shape:", x_test.shape)

    save_sample_grid(
        x_train,
        y_train,
        OUTPUT_DIR / "cifar10_sample_grid.png"
    )

    print("\nExtracting train features...")
    X_train_features = extract_features_from_dataset(x_train)

    print("\nExtracting test features...")
    X_test_features = extract_features_from_dataset(x_test)

    print("Feature vector length:", X_train_features.shape[1])

    print("\nTraining Linear SVM classifier...")
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=1.0,
            max_iter=10000,
            random_state=RANDOM_SEED
        )
    )

    train_start = time.time()
    model.fit(X_train_features, y_train)
    training_time = time.time() - train_start

    print("Evaluating model...")
    pred = model.predict(X_test_features)

    accuracy = accuracy_score(y_test, pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        pred,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_test,
        pred,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    cm = confusion_matrix(y_test, pred)

    # Save confusion matrix
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title("Task 1 - Classical ML Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "task1_confusion_matrix.png", dpi=200)
    plt.close()

    # Save metrics
    results_path = OUTPUT_DIR / "task1_classical_ml_results.txt"

    with open(results_path, "w", encoding="utf-8") as f:
        f.write("Task 1 - Classical Feature-Based Baseline\n")
        f.write("=" * 70 + "\n\n")

        f.write("Dataset: CIFAR-10\n")
        f.write(f"Training samples used: {TRAIN_SAMPLES}\n")
        f.write(f"Test samples used: {TEST_SAMPLES}\n\n")

        f.write("Feature extraction:\n")
        f.write("- HOG features for shape and texture information\n")
        f.write("- RGB color histogram features for color distribution\n")
        f.write(f"- Combined feature length: {X_train_features.shape[1]}\n\n")

        f.write("Classifier:\n")
        f.write("- Linear Support Vector Machine (Linear SVM)\n\n")

        f.write("Performance Metrics:\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Macro Precision: {precision:.4f}\n")
        f.write(f"Macro Recall: {recall:.4f}\n")
        f.write(f"Macro F1-score: {f1:.4f}\n")
        f.write(f"Training time: {training_time:.2f} seconds\n")
        f.write(f"Total runtime: {time.time() - start_time:.2f} seconds\n\n")

        f.write("Classification Report:\n")
        f.write(report)

    print("\nTask 1 completed successfully.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1-score: {f1:.4f}")
    print("Outputs saved to:", OUTPUT_DIR)
    print("Results file:", results_path)


if __name__ == "__main__":
    main()