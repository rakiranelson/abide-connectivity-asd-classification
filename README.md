# ABIDE Connectivity-Based Autism Classification

A machine learning pipeline that classifies autism spectrum disorder (ASD) vs. typically-developing controls from resting-state fMRI functional connectivity, using the [ABIDE Preprocessed Connectomes Project](http://preprocessed-connectomes-project.org/abide/) dataset. A custom PyTorch MLP is evaluated against a logistic-regression baseline using stratified k-fold cross-validation.

## Table of Contents

* [What it Does](#what-it-does)
* [Quick Start](#quick-start)
* [Model Evaluation](#evaluation)
* [Video Links](#video-links)
* [Individual Contributions](#individual-contributions)

# Motivation

Autism Spectrum Disorder (ASD) is typically diagnosed through behavioral observation, which is subjective and often happens later in childhood. Functional connectivity research has looked for brain connectivity patterns that could serve as more objective biomarkers for ASD. A lot of that work has used [ABIDE](https://fcon_1000.projects.nitrc.org/indi/abide/) as the standard public dataset, including [Nielsen et al. (2013)](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2013.00599/full) and [Heinsfeld et al. (2018)](https://pubmed.ncbi.nlm.nih.gov/29034163/), with reported classification accuracies in the 60–70% range.

# What it Does

This project loads preprocessed resting-state fMRI data from the ABIDE dataset (via `nilearn`), builds functional connectivity matrices for each subject from CC200 region-of-interest time series, and extracts flattened connectivity features for classification. Two models are trained and compared: a `BaselineLinear` logistic-regression-style modeland a custom `CustomMLP` architecture. Both are evaluated using stratified k-fold cross-validation, which preserves the ratio of ASD-to-control subjects and site representation in each fold. Training/validation loss and accuracy curves are saved per fold, and precision, recall, and F1 are computed in addition to accuracy. A hyperparameter search (learning rate, batch size, number of epochs) was run to select the final model configuration.

# Quick Start
Make sure you've completed [SETUP.md](SETUP.md) first (environment created,
dependencies installed).

### 1. Hyperparameter sweep (optional)

```bash
python3 -u src/tuning.py
```

This searches over learning rates, batch sizes, and epoch counts and saves results to `results/tuning/summary.csv`. This is the slowest step and took ~5 hours.

**This step is optional** as the winning values it found are already hardcoded as constants (`BEST_LR`, `BEST_BATCH_SIZE`, `BEST_NUM_EPOCHS`) at the top of the scripts below, so you don't need to re-run this to use the rest of the pipeline. Run it only if you want to reproduce or verify the search yourself.

### 2. Run the pipeline 

```bash
# Compare design choices (ReLU vs. tanh, emphasize_corr on/off) and (tangent-space vs pearson correlation)
python3 -u src/design_choice_comparison.py
python3 -u src/connectivity_comparison.py

# Compare BaselineLinear vs. CustomMLP architectures
python3 -u src/architecture_comparison.py

# Final cross-validation run, confirming the winning hyperparameters
# and design choices from previous steps
python3 -u src/train.py

# Train the final model on 100% of the data and save it
python3 -u src/final_model.py
```

Results will land in:
- `results/tuning/summary.csv`
- `results/architecture_comparison/summary.csv`
- `results/design_comparison/summary.csv`
- `models/<model_name>/model.pt` — final saved model weights

If your GPU isn't supported by the installed PyTorch build, see the GPU
notes in [SETUP.md](SETUP.md) for the CPU fallback.

### 3. Recreate CC200 region attribution plots (option)
1. Compute the region attributions.
```bash
python3 -u src/region_attribution.py
```
2. Create the plots and saved them by running the [region_attribution_plots.ipynb](notebooks/region_attribution_plots.ipynb) notebook.
> Find the plots in the `results/region_attribution/` directory

# Evaluation

The final `CustomMLP` model reaches **69.1% mean accuracy** on 5-fold stratified cross-validation, well above a majority-class baseline of 53.7% (predicting every subject as the more common class, 468/871 subjects).

| Metric | Value |
|---|---|
| Validation accuracy | 0.6912 ± 0.0193 |
| Precision | 0.6942 |
| Recall | 0.7439 |
| F1 | 0.7166 |

Metrics are recorded in [HERE](results/final_eval/CustomMLP/summary.csv).

For a deeper look at design-choice comparisons, how this compares to published ABIDE benchmarks, and region-level interpretability, see [`docs/design_decisions.md`](docs/design_decisions.md) and[`docs/results_summary.md`](docs/results_summary.md) .

# Video Links

### Project Demo:

[`videos/project_demo.mp4`](videos/project_demo.mp4)

### Technical Walkthrough:

[`videos/technical_walkthrough.mp4`](videos/technical_walkthrough.mp4)

# Individual Contributions

This project was completed individually.