
"""
Iris Flower Classification - Complete Machine Learning Project
Author: Ashish Sharma

Features:
- Data Loading (Iris Dataset)
- Full EDA (stats + plots)
- Feature Pair Visualization
- Model Training (Logistic Regression & Decision Tree)
- Accuracy Comparison
- Confusion Matrix + Interpretation
- CLI-based Prediction
"""

import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

def load_data():
    iris = load_iris(as_frame=True)
    df = iris.frame
    return df, iris.target_names

def eda(df):
    print("\n===== BASIC INFO =====")
    print(df.info())

    print("\n===== DESCRIPTION =====")
    print(df.describe())

    sns.countplot(x='target', data=df)
    plt.title("Class Distribution")
    plt.show()

    sns.pairplot(df, hue='target')
    plt.suptitle("Pairwise Feature Relationships", y=1.02)
    plt.show()

def train_and_evaluate(df):
    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    lr = LogisticRegression()
    dt = DecisionTreeClassifier(random_state=42)

    lr.fit(X_train, y_train)
    dt.fit(X_train, y_train)

    lr_pred = lr.predict(X_test)
    dt_pred = dt.predict(X_test)

    print("\n===== MODEL ACCURACY =====")
    print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
    print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))

    return lr, dt, scaler, X_test, y_test

def plot_confusion(model, X_test, y_test, name):
    cm = confusion_matrix(y_test, model.predict(X_test))
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(cmap="Blues")
    plt.title(name + " - Confusion Matrix")
    plt.show()

    print("""\nInterpretation:
- Diagonal values = correct predictions
- Off-diagonal values = misclassifications
- Most errors occur between similar species (Versicolor & Virginica)
""")

def predict(model, scaler, target_names, features):
    features = scaler.transform([features])
    pred = model.predict(features)[0]
    return target_names[pred]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", nargs=4, type=float,
                        help="sepal_length sepal_width petal_length petal_width")
    args = parser.parse_args()

    df, target_names = load_data()
    eda(df)

    lr, dt, scaler, X_test, y_test = train_and_evaluate(df)

    plot_confusion(lr, X_test, y_test, "Logistic Regression")
    plot_confusion(dt, X_test, y_test, "Decision Tree")

    if args.predict:
        result = predict(lr, scaler, target_names, args.predict)
        print("\nPredicted Species:", result)

if __name__ == "__main__":
    main()
