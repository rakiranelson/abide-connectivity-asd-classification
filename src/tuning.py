import joblib
from pathlib import Path
import pandas as pd

import torch
from load_data import load_abide
from preprocessing import clean_abide_data
from models import CustomMLP
from train import run_cross_validation, device
from utils import average_metrics, average_fold_accuracies


def save_tuning_results(results, model_name, save_dir="results/tuning"):
    """Save hyperparameter search results
    """
    out_dir = Path(save_dir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for r in results:
        row = {
            "lr": r["lr"],
            "batch_size": r["batch_size"],
            "num_epochs": r["num_epochs"],
        }
        row.update(r["mean_fold_accuracy"])  # adds mean_accuracy, std_accuracy
        row.update(r["mean_metrics"])        # adds precision, recall, f1
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    
    return summary_df

def try_hyperparameter_combinations(model_class, phenotypic, time_series, learning_rates, batch_sizes, num_epochs_list,
                 n_splits=5, device=torch.device('cpu')):
    """
    Try every combination of learning rate, batch size, and number of
    epochs
    """
    results = []

    for lr in learning_rates:
        for batch_size in batch_sizes:
            for num_epochs in num_epochs_list:
                print(f"\n### lr={lr}, batch_size={batch_size}, num_epochs={num_epochs} ###")

                fold_accuracies, fold_metrics = run_cross_validation(
                    model_class, phenotypic, time_series,
                    n_splits=n_splits, device=device,
                    lr=lr, batch_size=batch_size, num_epochs=num_epochs,
                )

                results.append({
                    "lr": lr,
                    "batch_size": batch_size,
                    "num_epochs": num_epochs,
                    "mean_fold_accuracy": average_fold_accuracies(fold_accuracies),
                    "mean_metrics": average_metrics(fold_metrics),
                })

    return results


if __name__ == "__main__":
    data = load_abide()
    time_series, phenotypic = clean_abide_data(data)
    
    results = try_hyperparameter_combinations(
        CustomMLP, phenotypic, time_series,
        learning_rates=[0.01, 0.005, 0.001, 0.0005, 0.0001],
        batch_sizes=[16, 32],
        num_epochs_list=[30, 50, 70],
        n_splits=5, device=device,
    )
    
    summary_df = save_tuning_results(results, model_name=CustomMLP.__name__)