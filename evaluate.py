import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from cnn import SimpleCNN
from lenet import LeNet5Modern
from mlp import MLP
from train import evaluate, get_dataloaders


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        out = model(x)
        preds = out.argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y.numpy())
    return np.array(all_labels), np.array(all_preds)


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": acc,
        "precision_macro": p_macro,
        "recall_macro": r_macro,
        "f1_macro": f1_macro,
        "precision_weighted": p_weighted,
        "recall_weighted": r_weighted,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm,
    }


def plot_cm(cm, title, save_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders(batch_size=64)

    models = {
        "MLP": MLP(),
        "SimpleCNN": SimpleCNN(),
        "LeNet5": LeNet5Modern(),
    }

    results = {}

    for name, model in models.items():
        model.load_state_dict(
            torch.load(f"{name.lower()}_best.pth", map_location=device)
        )
        model.to(device)

        y_true, y_pred = get_predictions(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred)
        results[name] = metrics

        print(f"\n===== {name} =====")
        print(f"Accuracy:          {metrics['accuracy']:.4f}")
        print(f"Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"Recall (macro):    {metrics['recall_macro']:.4f}")
        print(f"F1 (macro):        {metrics['f1_macro']:.4f}")
        print(f"Precision (w):     {metrics['precision_weighted']:.4f}")
        print(f"Recall (w):        {metrics['recall_weighted']:.4f}")
        print(f"F1 (w):            {metrics['f1_weighted']:.4f}")

        plot_cm(
            metrics["confusion_matrix"],
            f"{name} Confusion Matrix",
            f"cm_{name.lower()}.png",
        )

    # Bảng so sánh tổng hợp
    print("\n===== SUMMARY =====")
    print(f"{'Model':<12}{'Acc':<8}{'P(macro)':<10}{'R(macro)':<10}{'F1(macro)':<10}")
    for name, m in results.items():
        print(
            f"{name:<12}{m['accuracy']:<8.4f}{m['precision_macro']:<10.4f}"
            f"{m['recall_macro']:<10.4f}{m['f1_macro']:<10.4f}"
        )
