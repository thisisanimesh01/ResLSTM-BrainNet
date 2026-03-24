# 🧠 ResLSTM-BrainNet

**Brain Tumor Detection using ResNet50 + LSTM**

A deep learning system for **multi-class brain tumor classification** from MRI images.
Combines **ResNet50** (feature extraction) with **LSTM** (sequential learning) for high accuracy and robust performance.

---

## 🚀 Features

* Hybrid architecture: **ResNet50 + LSTM**
* Classifies MRI scans into:

  * Glioma
  * Meningioma
  * Pituitary
  * No Tumor
* ~**99% validation accuracy**
* **Grad-CAM** for model interpretability
* Performance evaluation with:

  * Accuracy/Loss graphs
  * Confusion matrix
  * Precision, Recall, F1-score

---

## 📂 Project Structure

```
ResLSTM-BrainNet/
│── models/        # Model architecture
│── scripts/       # Training & visualization
│── results/       # Output graphs & metrics
│── data/          # Dataset (excluded)
│── train.py       # Training script
│── requirements.txt
│── README.md
```

---

## ⚙️ Installation

```
git clone https://github.com/thisisanimesh01/ResLSTM-BrainNet.git
cd ResLSTM-BrainNet
pip install -r requirements.txt
```

---

## ▶️ Usage

**Train the model**

```
python3 scripts/train.py
```

**Visualize architecture**

```
python3 scripts/visualize_model.py
```

---

## 📊 Results

* Validation Accuracy: **~99%**
* Stable training & low loss
* Strong performance across all classes
* Grad-CAM confirms focus on tumor regions

---

## 🧠 Model Pipeline

```
Input MRI → ResNet50 → Feature Extraction → LSTM → Fully Connected → Output
```

---

## 📌 Future Work

* Improve generalization with larger datasets
* Deploy as a web application
* Real-time clinical integration

---

## 📜 License

For academic and research purposes only.
