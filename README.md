# Heart Failure Prediction Using Supervised Learning Models

## Project Overview
This project applies **supervised machine learning** techniques to predict the presence of heart disease based on patient clinical data.  
It compares:
- A **baseline heuristic algorithm**
- **k-Nearest Neighbors (kNN)** implemented from scratch
- **Logistic Regression** implemented from scratch

The work includes **exploratory data analysis (EDA)**, manual model implementation, evaluation across hyperparameters, and visualization of results.  
Full details and findings are documented in the [Supervised Learning Report](Supervised_Learning_Report.pdf).

---

## Dataset
Source: [Kaggle — Heart Disease Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)  
File: [`heart.csv`](heart.csv)  
**Attributes:** 11 clinical features + target label `HeartDisease` (0 = No, 1 = Yes)

---

## Tools & Libraries
- **Python 3.x**
- `NumPy`, `Pandas` for data manipulation
- `Matplotlib`, `Seaborn` for visualization
- `scikit-learn` (metrics only) `accuracy_score`, `classification_report`, `roc_auc_score`

---

## How to Run
1. Clone the repository:
```bash
git clone https://github.com/aliciamaranville/heart-failure-prediction.git
cd heart-failure-prediction
```

2. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Run the Script
```bash
python3 classifier.py
```
---

## Key Results
- Heuristic Algorithm: ~77% accuracy
- kNN: Best at k=7, 70/30 split with 89.86% accuracy
- Logistic Regression: Best at C=1, 70/30 split with 88.04% accuracy and AUC = 0.945
- Top Predictive Features: ST slope, chest pain type, exercise-induced angina, sex

