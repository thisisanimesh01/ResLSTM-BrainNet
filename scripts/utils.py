import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# =========================
# 1. TRAINING GRAPHS
# =========================
def plot_training(history):
    epochs = range(1, len(history['accuracy']) + 1)

    # Accuracy
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history['accuracy'], marker='o', label='Train Accuracy')
    plt.plot(epochs, history['val_accuracy'], marker='x', label='Val Accuracy')
    plt.title("Accuracy vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, "accuracy_plot.png"), dpi=300)
    plt.close()

    # Loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history['loss'], marker='o', label='Train Loss')
    plt.plot(epochs, history['val_loss'], marker='x', label='Val Loss')
    plt.title("Loss vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, "loss_plot.png"), dpi=300)
    plt.close()

    # Combined
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['accuracy'], label='Train Acc')
    plt.plot(epochs, history['val_accuracy'], label='Val Acc')
    plt.title("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "combined_plot.png"), dpi=300)
    plt.close()

    print("✅ Training graphs saved")


# =========================
# 2. CONFUSION MATRIX
# =========================
def plot_confusion_matrix(cm, classes):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")

    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()

    print("✅ Confusion matrix saved")


# =========================
# 3. PERFORMANCE GRAPH
# =========================
def plot_performance(report, classes):
    precision = [report[c]["precision"] for c in classes]
    recall = [report[c]["recall"] for c in classes]
    f1 = [report[c]["f1-score"] for c in classes]

    x = np.arange(len(classes))

    plt.figure(figsize=(8, 5))
    plt.bar(x - 0.2, precision, 0.2, label='Precision')
    plt.bar(x, recall, 0.2, label='Recall')
    plt.bar(x + 0.2, f1, 0.2, label='F1-score')

    plt.xticks(x, classes)
    plt.legend()
    plt.title("Class-wise Performance")

    plt.savefig(os.path.join(RESULTS_DIR, "performance.png"), dpi=300)
    plt.close()

    print("✅ Performance graph saved")

