import time
from train import run_cross_validation, device
from data.load_data import load_abide
from preprocessing import clean_abide_data
from models import CustomMLP
from utils import average_fold_accuracies, average_metrics
from architecture_comparison import save_comparison_results

# AI generated the print statements to tell where we are in the code execution

# Winning hyperparameters
BEST_LR = 0.001
BEST_BATCH_SIZE = 32
BEST_NUM_EPOCHS = 30

if __name__ == "__main__":
    print("Script started.")

    print("Loading ABIDE data...")
    data = load_abide()
    time_series, phenotypic = clean_abide_data(data)
    print(f"{len(time_series)} subjects ready.")

    results = []
    for emphasize_corr in [False, True]:
        for use_tanh in [False, True]:
            print(f"\n{'='*60}")
            print(f"emphasize_corr={emphasize_corr}, use_tanh={use_tanh}")
            print(f"{'='*60}")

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
                emphasize_corr=emphasize_corr,
                use_tanh=use_tanh,
                run_label=f"CustomMLP_corr{emphasize_corr}_tanh{use_tanh}",
            )
            print(f"Done in {(time.time() - start)/60:.1f} min")

            results.append(
                {
                    "emphasize_corr": emphasize_corr,
                    "use_tanh": use_tanh,
                    "mean_fold_accuracy": average_fold_accuracies(fold_accuracies),
                    "mean_metrics": average_metrics(fold_metrics),
                }
            )

    print("\nDESIGN CHOICE COMPARISON COMPLETE")
    print(results)

    summary_df = save_comparison_results(results, save_dir="results/design_comparison")
