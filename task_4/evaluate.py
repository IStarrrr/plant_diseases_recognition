from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


def _plot_confusion_matrix(cm: np.ndarray, class_names: List[str], title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0, vmax=1 if cm.max() <= 1 else None)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    if len(class_names) <= 50:
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=90, fontsize=6)
        ax.set_yticklabels(class_names, fontsize=6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=240)
    plt.close(fig)


def evaluate_model(model, test_loader, device, class_names: List[str], save_dir: Path) -> Dict[str, float]:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )

    report_text = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        zero_division=0,
    )
    print(report_text)

    cm = confusion_matrix(all_labels, all_preds)
    cm_path = save_dir / "confusion_matrix.png"
    _plot_confusion_matrix(cm, class_names, "Confusion Matrix", cm_path)

    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = np.nan_to_num(cm_norm)
    cm_norm_path = save_dir / "confusion_matrix_norm.png"
    _plot_confusion_matrix(cm_norm, class_names, "Confusion Matrix (Normalized)", cm_norm_path)

    save_dir.mkdir(parents=True, exist_ok=True)
    report_path = save_dir / "classification_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def plot_training_history(history: Dict[str, List[float]], save_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def compare_models(results_dict: Dict[str, Dict[str, float]], save_dir: Path) -> None:
    if not results_dict:
        print("No results to compare.")
        return

    header = f"{'Model':<15} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8}"
    lines = [header, "-" * len(header)]
    for name, metrics in results_dict.items():
        lines.append(
            f"{name:<15} {metrics['accuracy']:.4f} {metrics['precision']:.4f} "
            f"{metrics['recall']:.4f} {metrics['f1']:.4f}"
        )

    table_text = "\n".join(lines)
    print(table_text)

    labels = list(results_dict.keys())
    accs = [results_dict[m]["accuracy"] for m in labels]
    f1s = [results_dict[m]["f1"] for m in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, accs, width, label="Accuracy")
    ax.bar(x + width / 2, f1s, width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.legend()
    fig.tight_layout()

    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "model_comparison.txt").write_text(table_text, encoding="utf-8")
    fig.savefig(save_dir / "model_comparison.png", dpi=200)
    plt.close(fig)
