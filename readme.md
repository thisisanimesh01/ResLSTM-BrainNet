# 🧠 Brain Tumor Detection using ResNet50 + LSTM

A deep learning-based system for brain tumor classification using MRI images.
This project combines ResNet50 for feature extraction and LSTM for sequential learning to improve classification performance.

---

## 🚀 Features

* Hybrid Model: ResNet50 + LSTM
* Classifies MRI images into:

  * Glioma
  * Meningioma
  * Pituitary
  * No Tumor
* High accuracy (~99%)
* Grad-CAM visualization for interpretability
* Training & validation performance graphs
* Confusion matrix & class-wise metrics

---

## 📂 Project Structure

ResLSTM-BrainNet/
│── models/               # Model architecture
│── scripts/              # Training & visualization scripts
│── results/              # Outputs (graphs, confusion matrix, etc.)
│── data/                 # Dataset (not included)
│── train.py              # Training script
│── requirements.txt      # Dependencies

---

## ⚙️ Installation

git clone https://github.com/thisisanimesh01ResLSTM-BrainNet.git
cd ResLSTM-BrainNet

pip install -r requirements.txt

---

## ▶️ Usage

### Train the model

python3 scripts/train.py

### Visualize model architecture

python3 scripts/visualize_model.py

---

## 📊 Results

* Validation Accuracy: ~99%
* Low training & validation loss
* Strong performance across all classes
* Grad-CAM highlights tumor regions effectively

---

## 🧠 Model Overview

Input MRI → ResNet50 → Feature Extraction → LSTM → Fully Connected → Output Classes

---

## 📌 Future Work

* Improve generalization with larger datasets
* Deploy as a web-based diagnostic tool
* Integrate real-time prediction system

---

## 🤝 Contributing

Feel free to fork this repo and improve it!

---

## 📜 License

This project is for academic and research purposes.
