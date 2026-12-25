import matplotlib.pyplot as plt


def plot_history(histories):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, hist in histories.items():
        axes[0].plot(hist["train_loss"], label=f"{name} train")
        axes[0].plot(hist["val_loss"], "--", label=f"{name} val")
        axes[1].plot(hist["train_acc"], label=f"{name} train")
        axes[1].plot(hist["val_acc"], "--", label=f"{name} val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("learning_curves.png", dpi=150)
    plt.show()
