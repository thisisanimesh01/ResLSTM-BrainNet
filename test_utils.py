# 📁 test_utils.py

from scripts.utils import plot_results

# Simulated training history for testing
history = {
    'accuracy': [0.70, 0.80, 0.85, 0.90, 0.95],
    'val_accuracy': [0.68, 0.78, 0.82, 0.88, 0.93],
    'loss': [1.0, 0.8, 0.6, 0.4, 0.2],
    'val_loss': [1.1, 0.9, 0.7, 0.5, 0.3]
    
}

# Call the plot_results function
plot_results(history)
