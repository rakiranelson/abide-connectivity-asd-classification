import joblib
import time
from pathlib import Path
import pandas as pd

import torch
from data.load_data import load_abide
from preprocessing import clean_abide_data
from models import CustomMLP
from train import run_cross_validation, device
from utils import average_metrics, average_fold_accuracies


def save_tuning_results(results, model_name, save_dir="results/tuning"):
    """Save hyperparameter search results"""

    # Asked AI for boiler plate for a function to save results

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
        row.update(r["mean_metrics"])  # adds precision, recall, f1
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)

    return summary_df


def try_hyperparameter_combinations(
    model_class,
    phenotypic,
    time_series,
    learning_rates,
    batch_sizes,
    num_epochs_list,
    n_splits=5,
    device=torch.device("cpu"),
):
    """
    Try every combination of learning rate, batch size, and number of
    epochs
    """

    # AI generated the print statements to tell where we are in the code execution

    results = []

    total_combos = len(learning_rates) * len(batch_sizes) * len(num_epochs_list)
    combo_num = 0
    sweep_start = time.time()

    for lr in learning_rates:
        for batch_size in batch_sizes:
            for num_epochs in num_epochs_list:
                combo_num += 1
                combo_start = time.time()

                print(f"\n{'='*60}")
                print(
                    f"Combination {combo_num}/{total_combos}: lr={lr}, batch_size={batch_size}, num_epochs={num_epochs}"
                )
                print(f"{'='*60}")

                fold_accuracies, fold_metrics = run_cross_validation(
                    model_class,
                    phenotypic,
                    time_series,
                    n_splits=n_splits,
                    device=device,
                    lr=lr,
                    batch_size=batch_size,
                    num_epochs=num_epochs,
                    skip_plots=True,
                )

                results.append(
                    {
                        "lr": lr,
                        "batch_size": batch_size,
                        "num_epochs": num_epochs,
                        "mean_fold_accuracy": average_fold_accuracies(fold_accuracies),
                        "mean_metrics": average_metrics(fold_metrics),
                    }
                )

                combo_time = time.time() - combo_start
                avg_combo_time = (time.time() - sweep_start) / combo_num
                remaining = total_combos - combo_num
                print(
                    f"\nCombination {combo_num}/{total_combos} done in {combo_time/60:.1f} min "
                    f"— est. {avg_combo_time * remaining / 60:.1f} min remaining ({remaining} combos left)"
                )

    total_time = time.time() - sweep_start
    print(f"\n{'='*60}")
    print(f"COMPLETE: {total_combos} combinations finished in {total_time/60:.1f} min")
    print(f"{'='*60}")

    return results


if __name__ == "__main__":
    # AI generated the print statements to tell where we are in the code execution

    print("Script started.")

    print("Loading ABIDE data...")
    data = load_abide()
    print(f"Loaded {len(data.rois_cc200)} subjects.")

    print("Cleaning data...")
    time_series, phenotypic = clean_abide_data(data)
    print(f"{len(time_series)} subjects remain after cleaning.")

    print("Starting hyperparameter sweep...")

    results = try_hyperparameter_combinations(
        CustomMLP,
        phenotypic,
        time_series,
        learning_rates=[0.01, 0.005, 0.001, 0.0005, 0.0001],
        batch_sizes=[16, 32],
        num_epochs_list=[30, 50],
        n_splits=5,
        device=device,
    )

    summary_df = save_tuning_results(results, model_name=CustomMLP.__name__)
