import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_scatter(y_true, y_pred, title="Total Score Scatter"):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.5)
    ax.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--')
    ax.set_xlabel('True Score')
    ax.set_ylabel('Predicted Score')
    ax.set_title(title)
    plt.tight_layout()
    return fig

def plot_confusion_matrix(cm, classes):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    return fig