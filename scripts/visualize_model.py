# 📁 scripts/visualize_model.py

import torch
from torch.utils.tensorboard import SummaryWriter
from model_brain import ModelBrain
import os

def generate_model_architecture():
    model = ModelBrain(num_classes=4)
    model.eval()

    # Create dummy input tensor (batch size 1, 3 channels, 224x224 image size)
    dummy_input = torch.randn(1, 3, 224, 224)

    # Output path
    output_dir = '/Users/animesh/Desktop/python/BrainTumorDetection/results'
    os.makedirs(output_dir, exist_ok=True)

    # TensorBoard writer
    writer = SummaryWriter(log_dir=output_dir)
    writer.add_graph(model, dummy_input)
    writer.close()

    print(f"✅ Model graph saved to TensorBoard log at: {output_dir}")
    print(f"👉 Run this in your terminal to view:\n   tensorboard --logdir={output_dir}")

if __name__ == "__main__":
    generate_model_architecture()
