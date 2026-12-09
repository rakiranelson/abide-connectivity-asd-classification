from pathlib import Path
from matplotlib import pyplot as plt

# adapted from HW4 1-Recognition.ipynb assignment
def plot_training_curves(train_losses, val_accuracies, fold_num, model_name, save_dir="results/val_figs"):
    
    """Plot training loss and validation accuracy curves.

    Parameters
    ----------
    train_losses : list of float
        Training loss values for each epoch. Should have one value per epoch.
    val_accuracies : list of float
        Validation accuracy values for each epoch. Should have same length as
        train_losses. Accuracy values should be between 0 and 1 (or 0 and 100
        if using percentages).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses)
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True)

    ax2.plot(val_accuracies)
    ax2.set_title(f"Validation Accuracy Fold {fold_num}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True)

    out_dir = Path(save_dir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{fold_num}.png")
    plt.close(fig)