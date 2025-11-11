"""
Heart Disease Classification Experiments
Author: Alicia Maranville

"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score


# DATA LOADING / PREPROCESSING

df = pd.read_csv("heart.csv")

# One-hot encoding of categorical variables
categorical_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df_encoded.drop("HeartDisease", axis=1).values
y = df_encoded["HeartDisease"].values


# EDA: FEATURE DISTRIBUTION

def plot_feature_distribution(df, feature, target="HeartDisease"):
    """
    Quick visualization of a given feature's distribution stratified by the target variable.
    """
    sns.histplot(data=df, x=feature, hue=target, kde=True, element="step")
    plt.title(feature + " Distribution by " + target)
    plt.show()


# HEURISTIC CLASSIFIER

def heuristic_predict(row):
    """
    Rule-based heuristic classifier from specific conditions.
    """
    if (
        row["ChestPainType"] in ["TA", "ATA"]
        or row["ExerciseAngina"] == "Y"
        or (row["Age"] >= 55 and row["RestingBP"] > 130)
        or row["Cholesterol"] > 240
    ):
        return 1
    return 0

df["HeuristicPred"] = df.apply(heuristic_predict, axis=1)
heuristic_acc = accuracy_score(df["HeartDisease"], df["HeuristicPred"])

print("\nHeuristic Classifier Results")
print(f"Accuracy: {heuristic_acc:.3f}")
print(classification_report(df["HeartDisease"], df["HeuristicPred"]))


# MANUAL kNN IMPLEMENTATION

def knn_predict(X_train, y_train, X_test, k):
    """
    Manual implementation of k-Nearest Neighbors using Euclidean distance.
    Returns predicted labels for X_test.
    """
    preds = []
    for test_point in X_test:
        distances = np.sqrt(np.sum((X_train - test_point) ** 2, axis=1))
        neighbors = np.argsort(distances)[:k]
        preds.append(np.argmax(np.bincount(y_train[neighbors])))
    return np.array(preds)


# MANUAL LOGISTIC REGRESSION IMPLEMENTATION

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_reg_train(X, y, C, lr=0.05, n_iter=10000):
    """
    Logistic regression with gradient descent and L2 regularization.
    Returns learned weights and bias term.
    """
    m, n = X.shape
    w = np.zeros(n)
    b = 0.0
    lam = 1 / C # regularization term to add penalty

    for _ in range(n_iter):
        scores = np.dot(X, w) + b
        probs = sigmoid(scores)

        grad_w = np.dot(X.T, (probs - y)) / m + (lam / m) * w
        grad_b = np.sum(probs - y) / m

        w -= lr * grad_w
        b -= lr * grad_b

    return w, b


def log_reg_predict(X, w, b):
    """
    Predict labels and probabilities for logistic regression model.
    """
    scores = (np.dot(X, w) + b).astype(float)
    probs = sigmoid(scores)
    preds = (probs >= 0.5).astype(int)
    return probs, preds


# EXPERIMENTS

test_sizes = [0.2, 0.3, 0.4]
k_values = [3, 5, 7]
C_values = [0.01, 0.1, 1]

results_knn = []
results_lr = []

# kNN Experiments

print("\nRunning kNN Experiments\n")

for ts in test_sizes:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=ts, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    for k in k_values:
        preds = knn_predict(X_train_s, y_train, X_test_s, k)
        acc = accuracy_score(y_test, preds)

        results_knn.append({"test_size": ts, "k": k, "accuracy": acc})

        print(f"Test={ts:.1f}, k={k}, Acc={acc:.3f}")


# Best kNN result
best_knn = max(results_knn, key=lambda r: r["accuracy"])
print("\nBest kNN:", best_knn)


# Logistic Regression Experiments

print("\nRunning Logistic Regression Experiments\n")

for ts in test_sizes:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=ts, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    y_train_f = y_train.astype(float)
    y_test_f = y_test.astype(float)

    for C in C_values:
        w, b = log_reg_train(X_train_s, y_train_f, C)
        probs, preds = log_reg_predict(X_test_s, w, b)
        acc = accuracy_score(y_test_f, preds)
        auc = roc_auc_score(y_test_f, probs)

        results_lr.append({"test_size": ts, "C": C, "accuracy": acc, "auc": auc})

        print(f"Test={ts:.1f}, C={C}, Acc={acc:.3f}, AUC={auc:.3f}")

# Best Logistic Regression result
best_lr = max(results_lr, key=lambda r: r["accuracy"])
print("\nBest Logistic Regression:", best_lr)


# HEATMAPS

def plot_heatmap(results, x_key, y_key, val_key, title):
    xs = sorted(list(set([r[x_key] for r in results])))
    ys = sorted(list(set([r[y_key] for r in results])))

    Z = np.zeros((len(ys), len(xs)))
    for r in results:
        i = ys.index(r[y_key])
        j = xs.index(r[x_key])
        Z[i, j] = r[val_key]

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        Z,
        annot=True,
        fmt=".2f",
        xticklabels=[str(x) for x in xs],
        yticklabels=[str(y) for y in ys],
        cmap="YlGn",
    )
    plt.title(title)
    plt.xlabel(x_key)
    plt.ylabel(y_key)
    plt.tight_layout()
    plt.show()

plot_heatmap(results_knn, "k", "test_size", "accuracy", "kNN Accuracy")
plot_heatmap(results_lr, "C", "test_size", "accuracy", "Logistic Regression Accuracy")
plot_heatmap(results_lr, "C", "test_size", "auc", "Logistic Regression AUC")
