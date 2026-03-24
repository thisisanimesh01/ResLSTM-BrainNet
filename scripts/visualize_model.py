import torch
from model_brain import ModelBrain
from torchview import draw_graph
import os

def generate_model_architecture():
    # Initialize your model
    model = ModelBrain(num_classes=4)

    # Define the directory
    output_dir = os.path.join(os.getcwd(), "results")
    os.makedirs(output_dir, exist_ok=True)

    # Generate the graph
    # depth=2 keeps it high-level; increase to 3 or 4 to see inside sub-blocks
    model_graph = draw_graph(
        model,
        input_size=(1, 3, 224, 224),
        expand_nested=True,
        depth=2,
        device='cpu'
    )

    # Save as 'model_arc.png'
    output_path = os.path.join(output_dir, "model_arc")
    model_graph.visual_graph.render(output_path, format="png", cleanup=True)

    print(f"✅ Professional architecture saved at: {output_path}.png")

if __name__ == "__main__":
    generate_model_architecture()