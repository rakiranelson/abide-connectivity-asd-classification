import numpy as np

def average_metrics(fold_metrics):
    """Average a list of per-fold metric dicts into one dict of means."""
    keys = fold_metrics[0].keys()
    return {k: np.mean([m[k] for m in fold_metrics]) for k in keys}


def average_fold_accuracies(fold_accuracies):
    """Return mean and std of accuracy across folds."""
    fold_accuracies = np.array(fold_accuracies)
    return {
        "mean_accuracy": fold_accuracies.mean(),
        "std_accuracy": fold_accuracies.std(),
    }