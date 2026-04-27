# 🚢 Titanic Survival Prediction using PyTorch

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458)

## 📌 Overview
This repository contains a complete end-to-end Machine Learning pipeline built with **PyTorch** to predict passenger survival on the Titanic. The project automatically handles data ingestion, preprocessing, neural network training, evaluation, and artifact generation (plots, metrics, and model weights).

It is designed to be fully plug-and-play, making it perfect for running locally or directly in cloud environments like **Google Colab**.

---

## ✨ Key Features
* **Zero-Setup Data Handling:** The script automatically creates necessary directories and downloads the Titanic dataset directly from the web if it isn't found locally.
* **Robust Preprocessing:** Handles missing values (mean imputation for age, mode for embarked), drops non-predictive columns, and converts categorical features into numerical formats using One-Hot Encoding (`pd.get_dummies`).
* **Deep Learning Architecture:** Implements a multi-layer Feed-Forward Neural Network (FFN) utilizing PyTorch's `nn.Module`.
* **Automated Artifact Generation:** Automatically saves training history plots, a confusion matrix heatmap, classification reports, and the trained `.pth` model weights into an `output/` directory.

---

## 🧠 Model Architecture
The model is a Deep Neural Network designed for Binary Classification, utilizing **ReLU** activation for hidden layers and a **BCEWithLogitsLoss** criterion (which combines a Sigmoid layer and Binary Cross Entropy Loss).

| Layer | Type | Neurons | Activation |
| :--- | :--- | :--- | :--- |
| **Input** | Linear | `Input Features` | - |
| **Hidden 1** | Linear | 32 | `ReLU` |
| **Hidden 2** | Linear | 16 | `ReLU` |
| **Hidden 3** | Linear | 8 | `ReLU` |
| **Output** | Linear | 1 | `Sigmoid` (via BCEWithLogitsLoss) |

---


1. Install Dependencies
Ensure you have the required Python libraries installed:

Bash
pip install torch pandas numpy scikit-learn matplotlib seaborn
2. Execute the Script
Simply run the main Python file. You do not need to download the dataset manually; the script will do it for you.

Bash
python main.py