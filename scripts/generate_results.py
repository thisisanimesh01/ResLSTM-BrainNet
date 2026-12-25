import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model_brain import ModelBrain

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from PIL import Image
import cv2

# =========================
# CONFIG
# =========================
MODEL_PATH = "models/model_brain.pth"
TEST_DIR = "dataset/Testing"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

# =========================
# TRANSFORMS
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# =========================
# LOAD DATA
# =========================
test_data = datasets.ImageFolder(TEST_DIR, transform=transform)
test_loader = DataLoader(test_data, batch_size=16)

classes = test_data.classes

# =========================
# DEVICE
# =========================
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)

# =========================
# LOAD MODEL
# =========================
model = ModelBrain().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.eval()

# =========================
# 1. SAMPLE IMAGES
# =========================
fig, axes = plt.subplots(1, 4, figsize=(12, 4))

count = 0
for img, label in test_data:
    axes[count].imshow(img.permute(1,2,0).numpy()*0.5 + 0.5)
    axes[count].set_title(classes[label])
    axes[count].axis('off')
    count += 1
    if count == 4:
        break

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sample_images.png"))
plt.close()

# =========================
# 2. EVALUATION
# =========================
y_true, y_pred = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        y_pred.extend(preds.cpu().numpy())
        y_true.extend(labels.numpy())

from sklearn.metrics import confusion_matrix, classification_report

cm = confusion_matrix(y_true, y_pred)
report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)

# =========================
# 3. CONFUSION MATRIX
# =========================
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=classes, yticklabels=classes)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
plt.close()

# =========================
# 4. PERFORMANCE GRAPH
# =========================
precision = [report[c]["precision"] for c in classes]
recall = [report[c]["recall"] for c in classes]
f1 = [report[c]["f1-score"] for c in classes]

x = np.arange(len(classes))

plt.figure(figsize=(8,5))
plt.bar(x-0.2, precision, 0.2, label='Precision')
plt.bar(x, recall, 0.2, label='Recall')
plt.bar(x+0.2, f1, 0.2, label='F1-score')

plt.xticks(x, classes)
plt.legend()
plt.title("Class-wise Performance")
plt.savefig(os.path.join(RESULTS_DIR, "performance.png"))
plt.close()

# =========================
# 5. PREDICTION EXAMPLE
# =========================
img_path = test_data.samples[0][0]
image = Image.open(img_path).convert("RGB")

input_tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(input_tensor)
    pred = torch.argmax(output, 1).item()

plt.imshow(image)
plt.title(f"Prediction: {classes[pred]}")
plt.axis("off")
plt.savefig(os.path.join(RESULTS_DIR, "prediction_example.png"))
plt.close()

# =========================
# 6. GRAD-CAM (FIXED 🔥)
# =========================
def gradcam(model, image_tensor):
    gradients = []
    activations = []

    # 🔥 Use earlier layer (important fix)
    target_layer = model.feature_extractor[-2]

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    output = model(image_tensor)
    pred_class = output.argmax()

    model.zero_grad()
    output[0, pred_class].backward()

    grad = gradients[0]
    act = activations[0]

    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1).squeeze()

    cam = torch.relu(cam)

    if cam.max() != 0:
        cam = cam / cam.max()

    cam = cam.cpu().detach().numpy()

    handle_f.remove()
    handle_b.remove()

    return cam

# Generate Grad-CAM
cam = gradcam(model, input_tensor)

# Resize properly to match original image dimensions
cam_resized = cv2.resize(cam, (image.width, image.height))

plt.imshow(image)
plt.imshow(cam_resized, cmap='jet', alpha=0.5)
plt.axis('off')
plt.title("Grad-CAM")
plt.savefig(os.path.join(RESULTS_DIR, "gradcam.png"))
plt.close()

# =========================
# DONE
# =========================
print("\n✅ ALL RESULTS GENERATED SUCCESSFULLY!")
print("📁 Check 'results/' folder:")
print("✔ sample_images.png")
print("✔ confusion_matrix.png")
print("✔ performance.png")
print("✔ prediction_example.png")
print("✔ gradcam.png")