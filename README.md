# Applied Machine Learning (AML) Experiments

A collection of Applied Machine Learning experiments covering various domains, including finance, telecommunications, and healthcare.

## 🚀 Experiments Overview

### [EXP 4] Telecom Customer Churn Prediction
- **Goal**: Predict whether a customer will leave the telecom service provider.
- **Algorithms**: Logistic Regression, KNN, SVC, Decision Tree, Random Forest, Gradient Boosting.
- **Key Features**: Accuracy, Precision, Recall, and AUC-ROC comparison.

### [EXP 5] Tesla Stock Price Prediction
- **Goal**: Predict the future closing price of Tesla (TSLA) stock using historical data.
- **Algorithms**: Linear Regression.
- **Key Features**: Time-series analysis and price trend visualization.

### [EXP 6] Classification Model Comparison
- **Goal**: Evaluate and compare different classification algorithms on a standardized dataset.
- **Metrics**: Confusion Matrix, Accuracy Comparison.

### [EXP 7] Iris Species Classification
- **Goal**: Classic ML problem to classify Iris flowers into three species based on sepal and petal measurements.
- **Algorithms**: Decision Trees / Logistic Regression.

### [EXP 8] Credit Risk Assessment
- **Goal**: Assess the creditworthiness of individuals to minimize financial risk.
- **Approach**: 
  - Exploratory Data Analysis (EDA).
  - Feature Engineering and Selection using **Principal Component Analysis (PCA)**.
  - Multi-model evaluation (Logistic Regression, KNN, Naive Bayes, etc.).

### [EXP 9] Hand Gesture Recognition
- **Goal**: Recognizing hand gestures from surface Electromyography (sEMG) signals for prosthetic control.
- **Features**: Time-domain feature extraction (MAV, RMS) from sliding windows.
- **Algorithms**: Extra Trees, Random Forest, SVM.
- **Impact**: Real-time signal analysis for human-machine interface.

---

## 🛠️ Requirements

To run these experiments, you will need:
- Python 3.x
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

Install all dependencies using:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

## 📂 Structure
Each folder represents a standalone experiment and includes:
- `*.py` or `*.ipynb`: The source code.
- `dataset/`: (Optional) The data used for training and testing.
- `plots/` or images: Visualizations generated during evaluation.

---
*Created as part of AML Laboratory Work.*
