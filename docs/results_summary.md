# Results summary

## Final model performance

Below is the performance of the `CustomMLP` model that uses:
- 5-fold stratified cross-validation
- Model configurations: 
  - ReLU
  - no `emphasize_corr`
  - tangent-space connectivity
- Hyperparameters:
  - `lr = 0.001`, `batch_size = 32`, `num_epochs = 30`, `patience = 3`
  - `dropout_rate = 0.15` for inputs, `dropout_rate = 0.3` for the second hidden layer

### Mean performance metrics across the 5 folds (recorded [HERE](../results/final_eval/CustomMLP/summary.csv)):

<img src="../results/val_figs/CustomMLP_final_kfold/0.png" width="30%" /><img src="../results/val_figs/CustomMLP_final_kfold/1.png" width="30%" /><img src="../results/val_figs/CustomMLP_final_kfold/2.png" width="30%" />

<img src="../results/val_figs/CustomMLP_final_kfold/3.png" width="30%" /><img src="../results/val_figs/CustomMLP_final_kfold/4.png" width="30%" />


| metric | value |
|---|---|
| Validation accuracy | 0.6912 ± 0.0193 |
| Precision | 0.6942 |
| Recall | 0.7439 |
| F1 | 0.7166 |

## Design choice comparisons

### ReLU vs. tanh, with/without `emphasize_corr` (recorded [HERE](../results/design_comparison/summary.csv))
> Learn more about what `emphasize_corr` is [HERE](design_decisions.md#signed-squaring-vs-gcn-style-node-strength-normalization)

| emphasize_corr | activation | mean accuracy |
|---|---|---|
| False | ReLU | 0.6912 |
| False | tanh | 0.6889 |
| True | ReLU | 0.6763 |
| True | tanh | 0.6660 |

ReLU with no `emphasize_corr` performed best and was used for the final model.

### Tangent-space vs. correlation connectivity (recorded [HERE](../results/connectivity_comparison/summary.csv))

| connectivity kind | mean accuracy |
|---|---|
| tangent | 0.6912 |
| correlation | 0.5373 |

Tangent space connectivity performed better and was used for the final model.

### Architecture: CustomMLP vs. BaselineLinear (recorded [HERE](../results/architecture_comparison/summary.csv))

A majority-class classifier can serve as a naive floor for judging whether our models learned anything beyond the class imbalance. A classifier choosing the majority class would have a 53.73% accuracy.

| model | mean accuracy | mean precision | mean recall | mean f1 |
|---|---|---|---|---|
| CustomMLP | 0.6912 ± 0.0193 | 0.6942 | 0.7439 | 0.7166 |
| BaselineLinear | 0.6969 ± 0.0141 | 0.7171 | 0.7074| 0.7119 |


> BaselineLinear (a model is a linear layer takes input of size ~19000 and yields outputs of size 2) slightly outperformed CustomMLP in mean accuracy, though the difference is smaller than either model's own fold-to-fold standard deviation (0.0193 and 0.0141). A plausible explanation is the high-dimensional, low-sample-size setting in which this project operates (~19,900 connectivity features and under 900 samples). In these circumstances, simpler models with less capacity to overfit noise can often perform competitively with models of higher capacity. This is a known pattern in small-sample neuroimaging classification tasks, though confirming it specifically here would require testing both models across a range of training set sizes, which this project did not do.

## Region attribution (gradient-based feature attribution)
> See [region_attribution_plots.ipynb](../notebooks/region_attribution_plots.ipynb) and [region_attribution.py](../src/region_attribution.py)

To see what the model was actually looking at, we computed a *gradient x input* attribution score for each CC200 brain region try to discern roughly, "how much did this connectivity within particular regions influence the model's decision." We ran this three ways:

- **General**: every subject, using whatever class the model predicted for them. This shows what the model pays attention to overall, mixing together whatever drove it toward ASD for some people and toward control for others.
- **ASD-targeted**: only the subjects the model actually predicted as ASD, showing which connectivity features likely drove those specific ASD predictions.
- **Control-targeted**: only the subjects the model actually predicted as control, showing which connectivity features likely drove those specific control predictions.

**Findings:**

![CC200 regions by model attribution (ASD)](../results/region_attribution/CustomMLP_final_asd.png)
![CC200 regions by model attribution (control)](../results/region_attribution/CustomMLP_final_control.png)

- The ASD-targeted and control-targeted maps highlight mostly the same regions. These two maps have a Pearson correlation of `r=0.947`.
- One possibility for this outcome is that the model could be picking up on a difference in signal strength rather than which regions are involved. That is, the model could be relying on many weaker, spread-out signals when predicting ASD and stronger signals when predicting control. However, we can't confirm why from this analysis alone.


## Limitations

- Evaluated with random stratified k-fold, not leave-site-out; likely optimistic relative to a harder generalization test.
- This project only used static functional connectivity, a single correlation matrix summarizing each subject's whole scan. It doesn't capture how connectivity between regions changes over the course of the scan, which dynamic methods like sliding-window correlation (SWC) are built to pick up. If connectivity patterns tied to ASD show up more in how they change over time than in their overall average, this approach wouldn't catch that.
- The final CustomMLP (69.1% mean accuracy) didn't outperform the simpler BaselineLinear model (69.7% mean accuracy), and the difference between them is smaller than either model's own fold-to-fold variation, so it isn't a meaningful gap. With under 900 subjects and roughly 19,900 connectivity features, there may simply not be enough data for the added complexity of the MLP to pay off over a plain linear model. The honest takeaway is that this project's added architecture choices are comparable to, not better than, a much simpler baseline.