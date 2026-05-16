import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset

import torchvision
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# =========================
# PATHS
# =========================
BASE_DIR = Path(r"D:\Computer Vision Assignment 4")
DATASET_DIR = BASE_DIR / "Dataset" / "classification"
OUTPUT_DIR = BASE_DIR / "outputs" / "task4_transfer_learning"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# SETTINGS
# =========================
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
RANDOM_SEED = 42

TRAIN_SUBSET_SIZE = 8000
TEST_SUBSET_SIZE = 2000

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# DATA
# =========================
def get_dataloaders():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    full_train_aug = torchvision.datasets.CIFAR10(
        root=str(DATASET_DIR),
        train=True,
        download=True,
        transform=train_transform
    )

    full_train_plain = torchvision.datasets.CIFAR10(
        root=str(DATASET_DIR),
        train=True,
        download=True,
        transform=test_transform
    )

    full_test = torchvision.datasets.CIFAR10(
        root=str(DATASET_DIR),
        train=False,
        download=True,
        transform=test_transform
    )

    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_indices = torch.randperm(len(full_train_aug), generator=generator)[:TRAIN_SUBSET_SIZE]
    train_size = int(0.8 * TRAIN_SUBSET_SIZE)
    val_size = TRAIN_SUBSET_SIZE - train_size

    train_idx = train_indices[:train_size]
    val_idx = train_indices[train_size:]

    train_dataset = Subset(full_train_aug, train_idx)
    val_dataset = Subset(full_train_plain, val_idx)

    test_indices = torch.randperm(len(full_test), generator=generator)[:TEST_SUBSET_SIZE]
    test_dataset = Subset(full_test, test_indices)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader


# =========================
# MODEL
# =========================
def build_model():
    weights = MobileNet_V2_Weights.DEFAULT
    model = mobilenet_v2(weights=weights)

    # Freeze pretrained feature extractor
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier for CIFAR-10
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 10)
    )

    return model.to(DEVICE)


# =========================
# TRAIN / EVAL
# =========================
def train_one_epoch(model, dataloader, criterion, optimizer):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def evaluate(model, dataloader, criterion):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return running_loss / total, correct / total, np.array(all_labels), np.array(all_preds)


def plot_training_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Task 4 - Transfer Learning Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "task4_transfer_loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], marker="o", label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Task 4 - Transfer Learning Accuracy Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "task4_transfer_accuracy_curve.png", dpi=200)
    plt.close()


# =========================
# MAIN
# =========================
def main():
    start_time = time.time()

    print("Using device:", DEVICE)

    train_loader, val_loader, test_loader = get_dataloaders()

    print("Building MobileNetV2 transfer learning model...")
    model = build_model()

    criterion = nn.CrossEntropyLoss()

    # Only classifier parameters are trained
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    print("\nTraining transfer learning model...")

    train_start = time.time()

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc, _, _ = evaluate(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

    training_time = time.time() - train_start

    plot_training_curves(history)

    test_loss, test_acc, y_true, y_pred = evaluate(
        model,
        test_loader,
        criterion
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title("Task 4 - MobileNetV2 Transfer Learning Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "task4_transfer_confusion_matrix.png", dpi=200)
    plt.close()

    torch.save(model.state_dict(), OUTPUT_DIR / "task4_mobilenetv2_transfer_model.pth")

    results_path = OUTPUT_DIR / "task4_transfer_learning_results.txt"

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    with open(results_path, "w", encoding="utf-8") as f:
        f.write("Task 4 - Transfer Learning with MobileNetV2 Results\n")
        f.write("=" * 70 + "\n\n")

        f.write("Dataset: CIFAR-10\n")
        f.write(f"Training subset size: {TRAIN_SUBSET_SIZE}\n")
        f.write(f"Test subset size: {TEST_SUBSET_SIZE}\n")
        f.write(f"Device: {DEVICE}\n\n")

        f.write("Model:\n")
        f.write("- Architecture: MobileNetV2\n")
        f.write("- Pretraining: ImageNet pretrained weights\n")
        f.write("- Feature extractor: Frozen\n")
        f.write("- Classifier head: Replaced and trained for CIFAR-10\n")
        f.write(f"- Total parameters: {total_params}\n")
        f.write(f"- Trainable parameters: {trainable_params}\n\n")

        f.write("Training Configuration:\n")
        f.write(f"- Epochs: {EPOCHS}\n")
        f.write(f"- Batch size: {BATCH_SIZE}\n")
        f.write(f"- Learning rate: {LEARNING_RATE}\n")
        f.write("- Optimizer: Adam\n")
        f.write("- Loss function: CrossEntropyLoss\n")
        f.write("- Input size: 224x224\n")
        f.write("- Data augmentation: RandomHorizontalFlip\n\n")

        f.write("Final Training History:\n")
        f.write(f"- Final train loss: {history['train_loss'][-1]:.4f}\n")
        f.write(f"- Final train accuracy: {history['train_acc'][-1]:.4f}\n")
        f.write(f"- Final validation loss: {history['val_loss'][-1]:.4f}\n")
        f.write(f"- Final validation accuracy: {history['val_acc'][-1]:.4f}\n\n")

        f.write("Test Performance Metrics:\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Accuracy: {test_acc:.4f}\n")
        f.write(f"Macro Precision: {precision:.4f}\n")
        f.write(f"Macro Recall: {recall:.4f}\n")
        f.write(f"Macro F1-score: {f1:.4f}\n")
        f.write(f"Training time: {training_time:.2f} seconds\n")
        f.write(f"Total runtime: {time.time() - start_time:.2f} seconds\n\n")

        f.write("Classification Report:\n")
        f.write(report)

    print("\nTask 4 completed successfully.")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1-score: {f1:.4f}")
    print("Outputs saved to:", OUTPUT_DIR)
    print("Results file:", results_path)


if __name__ == "__main__":
    main()