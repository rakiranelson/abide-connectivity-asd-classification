# Design Decisions

This document walks through the key design choices made while building the connectivity-based ASD classifier, and the reasoning behind each one.

## ReLU vs. tanh

I was initially drawn to ReLU because it's the most commonly used activation function in neural networks generally. But my input features are flattened correlation matrices, which are bounded between -1 and 1 by construction. The bounded range made me reconsider whether ReLU, which is unbounded above and zeroes out everything below 0, was actually the best fit here, or whether a bounded activation like tanh might pair more naturally with bounded inputs.

There's also disagreement within prior ABIDE/connectome research about whichactivation function performs better for fMRI-derived classification tasks. So rather than picking one, I kept ReLU as the default and added `use_tanh` as a configurable switch, so both could be run through the exact same cross-validation setup and compared directly on this dataset.

> Note: ReLU achieved a higher accuracy than tanh for `CustomMLP`. Go [Here](./results_summary.md) for details.

## Signed-squaring vs. GCN-style node-strength normalization

Early on I was looking for ways to bring feature engineering into the pipeline beyond just the raw flattened correlation matrix. One idea I considered was encoding node strength directly into the features. Node strength would represent how strongly each brain region connects to the rest of the network .

Looking more into how GCN-style approaches normalize connectivity matrices, I found that their normalization scheme suppresses the influence of high-degree regions (hub-like areas) rather than amplifying it. I could have inverted the formula to amplify hub dominance instead, which would have pushed the features toward emphasizing hub-based structures, but
that wasn't the direction I wanted for this project, which wasn't meant to be hub-focused.

So I switched to **signed squaring** instead (i.e., `emphasize_corr`), which works at the per-connection level, independent of any region's overall connectivity strength. Squaring each value makes weak connections shrink further toward 0, while strong connections shrink by comparatively less since squaring always makes the raw number (>1) closer to zero. This would widen the relative gap between weak and strong connections.

## Tangent-space vs. correlation connectivity

I read about different ways a reprsenting correlation matrices for functional connectivity, but going in, I didn't know whether tangent-space projection or raw Pearson correlation would produce better features for this specific classification task and dataset. Given how much time the finding good hyperparameter sweep was already taking (4-5 hrs), I decided not to spend additional cross-validation runs testing both myself, and instead leaned on the fact that prior functional-connectivity classification papers found that tangent-space projection outperforming raw correlation including on this dataset, ABIDE. 

> Note: Tangent-space achieved a higher accuracy than correlation connectivity for `CustomMLP`. Go [Here](./results_summary.md) for details.


## LayerNorm vs. BatchNorm

I wanted to add a normalization option, especially after flagging that it
might help stabilize training with tanh activations. BatchNorm, however,
crashes on a batch of exactly 1 sample, which would have forced me to drop
any leftover samples that didn't evenly fill a batch. This could mean dropping up to 15 subjects in
depending on the batches. Given that the dataset is already fairly small, losing
that many samples wasn't something I was willing to do just to make BatchNorm
work.

LayerNorm normalizes per-sample rather than across a batch, so it works
regardless of batch size without needing to drop any training data. That
made it the clear choice here, independent of whichever activation function
ended up being used.

## AAL vs. CC200 parcellation atlas

Before settling on CC200, I ran an exploratory comparison between AAL (116 anatomical regions) and CC200 (200 functionally-defined regions) using a small sample of subjects, visualizing each atlas's regions colored by average temporal variance (see `notebooks/exploration.ipynb`).

The core concern with AAL is its region size. Each of AAL's 116 regions spans a large anatomical area, so any signal I compute per region is already an average across hundreds of thousands of voxels. Large anatomical regions can also contain multiple functionally distinct sub-populations of neurons that aren't all part of the same broader network and blending them into one averaged signal loses exactly the kind of distinction a classifier would need to pick up on.

The exploratory temporal-variance maps in the notebook support this. The AAL maps for both groups came out looking quite uniform. The CC200 maps, by contrast, showed much more distinct regions standing out from their neighbors in both groups. Since CC200's regions are smaller and functionality defined, they're less likely to blend together functionally distinct populations of voxels. That's why I moved forward with CC200 as the primary atlas for the rest of the project.
