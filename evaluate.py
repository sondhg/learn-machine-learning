"""Train, test và đánh giá MLP, SimpleCNN, LeNet-5 trên MNIST.

Chạy: python evaluate.py
Lưu model: python evaluate.py --save-model
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from cnn import SimpleCNN
from lenet import LeNet5Modern
from mlp import MLP

EPOCHS = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def predict(model, loader):
    """Trả về loss trung bình, nhãn thật và nhãn dự báo."""
    model.eval()
    loss_sum, y_true, y_pred = 0.0, [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(DEVICE))
            loss_sum += nn.functional.cross_entropy(
                out, y.to(DEVICE), reduction="sum"
            ).item()
            y_true += y.tolist()
            y_pred += out.argmax(1).tolist()
    return loss_sum / len(y_true), y_true, y_pred


def train(model, train_loader, val_loader):
    optimizer = optim.Adadelta(model.parameters(), lr=1.0)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = nn.functional.cross_entropy(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        scheduler.step()

        val_loss, y_true, y_pred = predict(model, val_loader)
        history["train_loss"].append(loss_sum / total)
        history["train_acc"].append(correct / total)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(accuracy_score(y_true, y_pred))
        print(
            f"  epoch {epoch}: train_acc={correct / total:.4f} "
            f"val_acc={history['val_acc'][-1]:.4f}"
        )
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save-model", action="store_true", help="lưu trọng số của 3 model"
    )
    args = parser.parse_args()

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    full_train = datasets.MNIST(
        "./data", train=True, download=True, transform=transform
    )
    test_set = datasets.MNIST("./data", train=False, download=True, transform=transform)
    train_set, val_set = random_split(
        full_train, [50000, 10000], generator=torch.Generator().manual_seed(42)
    )
    val_loader = DataLoader(val_set, batch_size=1000)
    test_loader = DataLoader(test_set, batch_size=1000)

    models = {"MLP": MLP, "SimpleCNN": SimpleCNN, "LeNet-5": LeNet5Modern}
    results, histories = {}, {}

    for name, model_class in models.items():
        print(name)
        torch.manual_seed(1)
        train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
        model = model_class().to(DEVICE)
        histories[name] = train(model, train_loader, val_loader)
        if args.save_model:
            torch.save(model.state_dict(), f"{name}.pt")

        _, y_true, y_pred = predict(model, test_loader)
        # precision, recall, F1: trung bình cộng của 10 lớp (macro)
        results[name] = [
            accuracy_score(y_true, y_pred),
            precision_score(y_true, y_pred, average="macro"),
            recall_score(y_true, y_pred, average="macro"),
            f1_score(y_true, y_pred, average="macro"),
        ]
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, cmap="Blues")
        plt.title(name)
        plt.savefig(f"cm_{name}.png", dpi=150)
        plt.close()

    for key, label in [("loss", "Loss"), ("acc", "Accuracy")]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
        for ax, (name, h) in zip(axes, histories.items()):
            ax.plot(range(1, EPOCHS + 1), h[f"train_{key}"], label="train")
            ax.plot(range(1, EPOCHS + 1), h[f"val_{key}"], label="validation")
            ax.set(title=name, xlabel="Epoch", ylabel=label)
            ax.legend()
        fig.tight_layout()
        fig.savefig(f"{key}_curves.png", dpi=150)
        plt.close(fig)

    # Biểu đồ so sánh 3 model trên tập validation (dùng cho slide)
    for key, label in [("loss", "Loss"), ("acc", "Accuracy")]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, h in histories.items():
            ax.plot(range(1, EPOCHS + 1), h[f"val_{key}"], marker="o", label=name)
        ax.set(title=f"Validation {label}", xlabel="Epoch", ylabel=label)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"compare_{key}.png", dpi=200)
        plt.close(fig)

    print(f"\n{'Model':<10} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    for name, m in results.items():
        print(f"{name:<10} {m[0]:>9.4f} {m[1]:>10.4f} {m[2]:>8.4f} {m[3]:>8.4f}")

    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Accuracy", "Precision", "Recall", "F1"])
        for name, m in results.items():
            writer.writerow([name] + [f"{v:.4f}" for v in m])


if __name__ == "__main__":
    main()
