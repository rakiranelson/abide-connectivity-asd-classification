# ABIDE Connectivity-Based Autism Classification

A machine learning pipeline that classifies autism spectrum disorder (ASD) vs. typically-developing controls from resting-state fMRI functional connectivity, using the ABIDE Preprocessed Connectomes Project dataset. A custom PyTorch MLP is evaluated against a logistic-regression baseline using stratified k-fold cross-validation.

## Table of Contents

* [What it Does](#what-it-does)
* [Quick Start](#quick-start)
* [Model Evaluation](#evaluation)
* [Video Links](#video-links)
* [Individual Contributions](#individual-contributions)

# What it Does

This project loads preprocessed resting-state fMRI data from the ABIDE dataset (via `nilearn`), builds functional connectivity matrices for each subject from CC200 region-of-interest time series, and extracts flattened connectivity features for classification. Two models are trained and compared: a `BaselineLinear` logistic-regression-style modeland a custom `CustomMLP` architecture. Both are evaluated using stratified k-fold cross-validation, which preserves the ratio
of ASD-to-control subjects in each fold. Training/validation loss and accuracy curves are saved per
fold, and precision, recall, and F1 are computed in addition to accuracy. A hyperparameter search
(learning rate, batch size, number of epochs) was run to select the final model configuration.

# Quick Start
Make sure you've completed [SETUP.md](SETUP.md) first (environment created,
dependencies installed).

### 1. Hyperparameter sweep (optional)

```bash
python3 -u src/tuning.py
```

This searches over learning rates, batch sizes, and epoch counts and saves
results to `results/tuning/summary.csv`. This is the slowest step and took ~5 hours.

**This step is optional** as the
winning values it found are already hardcoded as constants (`BEST_LR`, `BEST_BATCH_SIZE`, `BEST_NUM_EPOCHS`) at the top of the scripts below, so you don't need to re-run this to use the rest of the pipeline. Run it only if you want to reproduce or verify the search yourself.

### 2. Run the pipeline 

```bash
# Compare design choices (ReLU vs. tanh, emphasize_corr on/off)
python3 -u src/design_choice_comparison.py

# Compare BaselineLinear vs. CustomMLP architectures
python3 -u src/architecture_comparison.py

# Final cross-validation run, confirming the winning hyperparameters
# and design choices from previous steps
python3 -u src/train.py

# Train the final model on 100% of the data and save it
python3 -u src/final_model.py
```

Results land in:
- `results/tuning/summary.csv`
- `results/architecture_comparison/summary.csv`
- `results/design_comparison/summary.csv`
- `models/<model_name>/model.pt` — final saved model weights

If your GPU isn't supported by the installed PyTorch build, see the GPU
notes in `SETUP.md` for the CPU fallback.

# Evaluation

<!-- _TODO: fill in with final results once available._

Final cross-validation results for `CustomMLP` (5-fold, stratified by diagnosis group) are saved in
[`results/final_eval/CustomMLP/fold_results.csv`](results/final_eval/CustomMLP/fold_results.csv) and
[`run_info.json`](results/final_eval/CustomMLP/run_info.json).

| Model | Mean Accuracy | Std | Precision | Recall | F1 |
|---|---|---|---|---|---|
| BaselineLinear | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| CustomMLP | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

_(Consider including a sample training-curve screenshot from `results/val_figs/` here.)_ -->

# Video Links

<!-- - **Project Demo:** _(link coming soon)_
- **Technical Walkthrough:** _(link coming soon)_ -->

# Individual Contributions

This project was completed individually.