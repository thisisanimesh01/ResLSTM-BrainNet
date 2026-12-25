import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model_brain import ModelBrain
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm
import os
from utils import plot_confusion_matrix, plot_performance

# =========================
# CONFIG
# =========================
MODEL_PATH = "models/model_brain.pth"
TEST_DIR = "dataset/Testing"
BATCH_SIZE = 16

# =========================
# CHECK PATHS
# =========================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}")

if not os.path.exists(TEST_DIR):
    raise FileNotFoundError(f"❌ Test dataset not found at {TEST_DIR}")

# =========================
# TRANSFORMS
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# =========================
# LOAD DATA
# =========================
print("📂 Loading test dataset...")
test_data = datasets.ImageFolder(TEST_DIR, transform=transform)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

print(f"✅ Found {len(test_data)} test images")
print(f"📌 Classes: {test_data.classes}")

# =========================
# DEVICE
# =========================
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)
print(f"⚙️ Using device: {device}")

# =========================
# LOAD MODEL
# =========================
print("🧠 Loading model...")
model = ModelBrain().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.eval()

print("✅ Model loaded successfully!")

# =========================
# EVALUATION
# =========================
y_true = []
y_pred = []

print("\n🔍 Evaluating model...\n")

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Evaluating", ncols=100):
        images = images.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        y_pred.extend(preds.cpu().numpy())
        y_true.extend(labels.numpy())

cm = confusion_matrix(y_true, y_pred)
report = classification_report(y_true, y_pred, target_names=test_data.classes, output_dict=True)
plot_confusion_matrix(cm, test_data.classes)
plot_performance(report, test_data.classes)

# =========================
# RESULTS
# =========================
acc = accuracy_score(y_true, y_pred)

print("\n" + "="*50)
print(f"✅ Test Accuracy: {acc * 100:.2f}%")
print("="*50)

print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=test_data.classes))

print("📉 Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\n🎉 Evaluation Complete!")