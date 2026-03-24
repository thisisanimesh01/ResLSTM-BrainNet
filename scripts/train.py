# 📁 scripts/train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from model_brain import ModelBrain
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import os

# ✅ Import correct function
from utils import plot_training

# =========================
# CONFIG
# =========================
DATA_DIR = "dataset/Training"
TEST_DIR = "dataset/Testing"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model_brain.pth")

BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
VAL_SPLIT = 0.2

# =========================
# CREATE FOLDERS
# =========================
os.makedirs(MODEL_DIR, exist_ok=True)

# =========================
# TRANSFORMS
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# =========================
# DATASET
# =========================
full_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
test_data = datasets.ImageFolder(TEST_DIR, transform=transform)

# Train/Validation split
train_size = int((1 - VAL_SPLIT) * len(full_dataset))
val_size = len(full_dataset) - train_size
train_data, val_data = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =========================
# MODEL
# =========================
model = ModelBrain().to(device)

# =========================
# LOSS & OPTIMIZER
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# =========================
# TRAINING
# =========================
best_val_acc = 0

history = {
    "accuracy": [],
    "val_accuracy": [],
    "loss": [],
    "val_loss": []
}

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    # ---- TRAIN ----
    model.train()
    train_loss, correct, total = 0, 0, 0

    loop = tqdm(train_loader, desc="Training", leave=False)

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

        loop.set_postfix(loss=loss.item())

    train_acc = correct / total
    train_loss = train_loss / len(train_loader)

    # ---- VALIDATION ----
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation", leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, preds = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (preds == labels).sum().item()

    val_acc = val_correct / val_total
    val_loss = val_loss / len(val_loader)

    # ---- SAVE HISTORY ----
    history["accuracy"].append(train_acc)
    history["val_accuracy"].append(val_acc)
    history["loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    print(f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # ---- SAVE BEST MODEL ----
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_PATH)
        print("✅ Best model saved!")

# =========================
# TEST EVALUATION
# =========================
print("\n🔍 Evaluating on Test Data...")

model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

y_true, y_pred = [], []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing"):
        images = images.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        y_pred.extend(preds.cpu().numpy())
        y_true.extend(labels.numpy())

print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=test_data.classes))

print("📉 Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# =========================
# GENERATE TRAINING GRAPHS
# =========================
plot_training(history)

print("\n🎉 Training Complete!")
print("📁 All graphs saved in 'results/' folder")