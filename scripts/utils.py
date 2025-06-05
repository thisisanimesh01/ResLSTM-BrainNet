# 📁 scripts/utils.py

import os
import matplotlib.pyplot as plt

def plot_results(history):
    # Define the directory to save results
    results_dir = '/Users/animesh/Desktop/python/BrainTumorDetection/results'
    
    # Create the directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)

    # Plot Accuracy
    plt.figure(figsize=(10, 5))
    plt.plot(history['accuracy'], label='Training Accuracy', marker='o')
    plt.plot(history['val_accuracy'], label='Validation Accuracy', marker='x')
    plt.title('Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    accuracy_path = os.path.join(results_dir, 'accuracy_plot.png')
    plt.savefig(accuracy_path)
    plt.close()

    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(history['loss'], label='Training Loss', marker='o')
    plt.plot(history['val_loss'], label='Validation Loss', marker='x')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    loss_path = os.path.join(results_dir, 'loss_plot.png')
    plt.savefig(loss_path)
    plt.close()

    print(f"✅ Plots saved to: \n- {accuracy_path}\n- {loss_path}")
