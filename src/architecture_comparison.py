import time
from pathlib import Path
import pandas as pd

from train import run_cross_validation, device
from data.load_data import load_abide
from preprocessing import clean_abide_data
from models import BaselineLinear, CustomMLP
from utils import average_fold_accuracies, average_metrics

# AI generated the print statements to tell where we are in the code execution


def save_comparison_results(results, save_dir="results/architecture_comparison"):
    # Asked AI for boiler plate for a function to save results (modified from save_tuning_results() in tuning.py)

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for r in results:
        row = {
            k: v
            for k, v in r.items()
            if k not in ("mean_fold_accuracy", "mean_metrics")
        }
        row.update(r["mean_fold_accuracy"])  # adds mean_accuracy, std_accuracy
        row.update(r["mean_metrics"])  # adds precision, recall, f1
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)

    return summary_df


# Winning hyperparameters
BEST_LR = 0.001
BEST_BATCH_SIZE = 32
BEST_NUM_EPOCHS = 50

# Winner from design_choice_comparison.py + connectivity_comparison.py
EMPHASIZE_CORR = False
USE_TANH = False
CONNECTIVITY_KIND = "tangent"

if __name__ == "__main__":
    # AI generated the print statements to tell where we are in the code execution

    print("Script started.")

    print("Loading ABIDE data...")
    data = load_abide()
    time_series, phenotypic = clean_abide_data(data)
    print(f"{len(time_series)} subjects ready.")

    results = []
    for model_class in [BaselineLinear, CustomMLP]:
        print(f"\n{'='*60}\n{model_class.__name__}\n{'='*60}")
        start = time.time()

        model_kwargs = {}
        if model_class is CustomMLP:
            model_kwargs["use_tanh"] = USE_TANH

        fold_accuracies, fold_metrics = run_cross_validation(
            model_class,
            phenotypic,
            time_series,
            n_splits=5,
            device=device,
            lr=BEST_LR,
            batch_size=BEST_BATCH_SIZE,
            num_epochs=BEST_NUM_EPOCHS,
            emphasize_corr=EMPHASIZE_CORR,
            connectivity_kind=CONNECTIVITY_KIND,
            run_label=f"{model_class.__name__}_architecture_comparison",
            **model_kwargs,
        )
        print(f"Done in {(time.time() - start)/60:.1f} min")

        results.append(
            {
                "model": model_class.__name__,
                "mean_fold_accuracy": average_fold_accuracies(fold_accuracies),
                "mean_metrics": average_metrics(fold_metrics),
            }
        )

    print("\nARCHITECTURE COMPARISON COMPLETE")
    print(results)

    summary_df = save_comparison_results(results)
