"""
After running decision_choice_comparison.py and finding out my intuition was wrong,
I decided to test type of connectivity matrix yields better validation accuracy

I asked AI to generate this file and it reflects the same structure in decision_choice_comparison.py and architecture_comparison.py

"""

import time
from train import run_cross_validation, device
from data.load_data import load_abide
from preprocessing import clean_abide_data
from models import CustomMLP
from utils import average_fold_accuracies, average_metrics
from architecture_comparison import save_comparison_results

BEST_LR = 0.001
BEST_BATCH_SIZE = 32
BEST_NUM_EPOCHS = 30
EMPHASIZE_CORR = False  # winning value from design_choice_comparison.py
USE_TANH = False  # winning value from design_choice_comparison.py

if __name__ == "__main__":
    print("Script started.")
    print("Loading ABIDE data...")
    data = load_abide()
    time_series, phenotypic = clean_abide_data(data)
    print(f"{len(time_series)} subjects ready.")

    results = []
    for kind in ["correlation", "tangent"]:
        print(f"\n{'='*60}\nconnectivity kind={kind}\n{'='*60}")
        start = time.time()
        fold_accuracies, fold_metrics = run_cross_validation(
            CustomMLP,
            phenotypic,
            time_series,
            n_splits=5,
            device=device,
            lr=BEST_LR,
            batch_size=BEST_BATCH_SIZE,
            num_epochs=BEST_NUM_EPOCHS,
            emphasize_corr=EMPHASIZE_CORR,
            use_tanh=USE_TANH,
            connectivity_kind=kind,
            run_label=f"CustomMLP_kind_{kind}",
        )
        print(f"Done in {(time.time() - start)/60:.1f} min")
        results.append(
            {
                "connectivity_kind": kind,
                "mean_fold_accuracy": average_fold_accuracies(fold_accuracies),
                "mean_metrics": average_metrics(fold_metrics),
            }
        )

    print("\nCONNECTIVITY COMPARISON COMPLETE")
    print(results)
    summary_df = save_comparison_results(
        results, save_dir="results/connectivity_comparison"
    )
