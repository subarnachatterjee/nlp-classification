"""
Plot confusion matrices and F1 comparison chart
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"

def plot_confusion_matrices(results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, data) in zip(axes, results.items()):
        cm = np.array(data["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['neg', 'pos'],
                    yticklabels=['neg', 'pos'])
        ax.set_title(f"{name}\nF1: {data['f1_weighted']}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=150)
    print("Saved confusion_matrices.png")

def plot_f1_comparison(results):
    names = list(results.keys())
    f1s   = [results[n]["f1_weighted"] for n in names]
    plt.figure(figsize=(8, 4))
    bars = plt.bar(names, f1s, color=['#4C72B0', '#DD8452', '#55A868'])
    plt.ylim(0.7, 1.0)
    plt.ylabel("F1 Score (weighted)")
    plt.title("Model Comparison — IMDb Sentiment")
    for bar, f1 in zip(bars, f1s):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.005,
                 f"{f1:.4f}", ha='center', fontsize=11)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "f1_comparison.png", dpi=150)
    print("Saved f1_comparison.png")

def generate_all(results):
    plot_confusion_matrices(results)
    plot_f1_comparison(results)
