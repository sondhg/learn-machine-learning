import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


class FCNN(nn.Module):
    """Fully connected network for 32x32 MNIST inputs."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 32, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.network(x)


class CompactCNN(nn.Module):
    """Compact 2-convolution CNN: 1-8-16 channels."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, 32),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class LeNet5(nn.Module):
    """LeNet-5-style architecture for MNIST padded to 32x32."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODEL_CLASSES = {"FCNN": FCNN, "CompactCNN": CompactCNN, "LeNet5": LeNet5}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )


def estimate_macs(model: nn.Module) -> int:
    """Approximate MACs for one forward pass."""
    macs = 0
    height, width = 32, 32
    channels = 1
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            if module.padding:
                output_height = height
                output_width = width
            else:
                output_height = (
                    height - module.kernel_size[0] + 2 * sum(module.padding)
                ) // module.stride[0] + 1
                output_width = (
                    width - module.kernel_size[1] + 2 * sum(module.padding)
                ) // module.stride[1] + 1
            macs += (
                module.in_channels
                * module.out_channels
                * module.kernel_size[0]
                * module.kernel_size[1]
                * output_height
                * output_width
            )
            height, width, channels = output_height, output_width, module.out_channels
        elif isinstance(module, nn.AvgPool2d) or isinstance(module, nn.MaxPool2d):
            height = (height - module.kernel_size) // module.stride + 1
            width = (width - module.kernel_size) // module.stride + 1
        elif isinstance(module, nn.Linear):
            macs += module.in_features * module.out_features
    return macs


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.size(0)
        correct += (output.argmax(dim=1) == target).sum().item()
    dataset_size = len(loader.dataset)
    return total_loss / dataset_size, correct / dataset_size


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_predictions = []
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item() * data.size(0)
            all_targets.extend(target.cpu().tolist())
            all_predictions.extend(output.argmax(dim=1).cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_predictions, average="macro", zero_division=0
    )
    accuracy = np.mean(np.asarray(all_targets) == np.asarray(all_predictions))
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "targets": all_targets,
        "predictions": all_predictions,
    }


def plot_confusion_matrix(targets, predictions, title, output_path):
    matrix = confusion_matrix(targets, predictions, labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    tick_marks = np.arange(10)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)
    threshold = matrix.max() / 2
    for row in range(10):
        for column in range(10):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(histories, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, history in histories.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], marker="o", label=name)
        axes[1].plot(epochs, history["train_accuracy"], marker="o", label=name)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Training accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].grid(alpha=0.3)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(results, output_path):
    names = list(results)
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for index, (metric, label) in enumerate(zip(metrics, labels)):
        values = [results[name][metric] * 100 for name in names]
        ax.bar(x + (index - 1.5) * width, values, width, label=label)
    ax.set_xticks(x, names)
    ax.set_ylabel("Phần trăm (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Compare FCNN and CNN architectures on MNIST"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", choices=["all", *MODEL_CLASSES], default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cpu")
    if not args.no_cuda:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device("xpu")
    print(f"Device: {device}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    transform_set = transforms.Compose(
        [
            transforms.Pad(2),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    full_train = datasets.MNIST(
        "./data", train=True, download=True, transform=transform_set
    )
    test_dataset = datasets.MNIST(
        "./data", train=False, download=True, transform=transform_set
    )
    train_dataset, validation_dataset = random_split(
        full_train, [54_000, 6_000], generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1000,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1000,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    model_names = list(MODEL_CLASSES) if args.model == "all" else [args.model]
    results = {}
    histories = {}
    criterion = nn.CrossEntropyLoss()

    for name in model_names:
        print(f"\n=== Training {name} ===")
        seed_everything(args.seed)
        model = MODEL_CLASSES[name]().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "validation_loss": [],
            "validation_accuracy": [],
        }
        start_time = time.perf_counter()
        epochs = 1 if args.dry_run else args.epochs

        for epoch in range(1, epochs + 1):
            train_loss, train_accuracy = train_one_epoch(
                model, train_loader, optimizer, criterion, device
            )
            validation = evaluate(model, validation_loader, criterion, device)
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)
            history["validation_loss"].append(validation["loss"])
            history["validation_accuracy"].append(validation["accuracy"])
            print(
                f"Epoch {epoch:02d}: train_loss={train_loss:.4f}, train_acc={train_accuracy:.4%}, val_acc={validation['accuracy']:.4%}"
            )

        training_time = time.perf_counter() - start_time
        test_result = evaluate(model, test_loader, criterion, device)
        result = {
            "input_size": "1x32x32",
            "parameters": count_parameters(model),
            "macs": estimate_macs(model),
            "training_time_seconds": round(training_time, 2),
            "accuracy": test_result["accuracy"],
            "precision": test_result["precision"],
            "recall": test_result["recall"],
            "f1": test_result["f1"],
        }
        results[name] = result
        histories[name] = history
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        plot_confusion_matrix(
            test_result["targets"],
            test_result["predictions"],
            f"Confusion Matrix - {name}",
            args.output_dir / f"confusion_matrix_{name}.png",
        )

    plot_learning_curves(histories, args.output_dir / "learning_curves.png")
    plot_metric_comparison(results, args.output_dir / "metric_comparison.png")

    dataframe = pd.DataFrame.from_dict(results, orient="index")
    dataframe.index.name = "model"
    dataframe.to_csv(args.output_dir / "results.csv")

    with (args.output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "seed": args.seed,
                "epochs": epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "device": str(device),
                "results": results,
            },
            file,
            indent=2,
        )

    print("\n=== Results (%) ===")
    print(
        dataframe[
            [
                "input_size",
                "parameters",
                "macs",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "training_time_seconds",
            ]
        ].to_string(
            formatters={
                "accuracy": lambda value: f"{value * 100:.2f}",
                "precision": lambda value: f"{value * 100:.2f}",
                "recall": lambda value: f"{value * 100:.2f}",
                "f1": lambda value: f"{value * 100:.2f}",
            }
        )
    )


if __name__ == "__main__":
    main()
