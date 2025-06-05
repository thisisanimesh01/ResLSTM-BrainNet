# 📁 scripts/predict.py

import torch
from torchvision import transforms
from PIL import Image
from model_brain import ModelBrain

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def predict_image(image_path):
    model = ModelBrain()
    model.load_state_dict(torch.load("/Users/animesh/Desktop/python/BrainTumorDetection/models/model_brain.pth", map_location=torch.device('cpu')))
    model.eval()

    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)  # batch of 1

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)

    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    return class_names[predicted.item()]
