"""
Train and evaluate 3 model variants:
- Logistic Regression
- Naive Bayes
- SVM
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report, f1_score, accuracy_score, confusion_matrix
)
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Naive Bayes":         MultinomialNB(),
    "SVM":                 LinearSVC(max_iter=2000, random_state=42),
}

def train_and_evaluate(X_train, X_test, y_train, y_test):
    RESULTS_DIR.mkdir(exist_ok=True)
    all_results = {}

    for name, model in MODELS.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        f1  = f1_score(y_test, y_pred, average='weighted')
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred).tolist()

        all_results[name] = {
            "f1_weighted": round(f1, 4),
            "accuracy":    round(acc, 4),
            "report":      report,
            "confusion_matrix": cm,
        }
        print(f"  F1: {f1:.4f} | Accuracy: {acc:.4f}")

    # Save results
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to results/metrics.json")

    return all_results
