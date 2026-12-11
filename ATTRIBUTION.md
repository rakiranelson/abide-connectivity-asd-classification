# Attribution

This file documents attribution for AI-assisted code, external datasets, libraries, and reference
material used in this project. It is a living document and will be updated as the project progresses.

## AI Usage

Parts of this project were developed with the assistance of generative AI (Claude, by Anthropic).
AI assistance was used for things like:
- Debugging Python/PyTorch errors and tracebacks
- Explaining syntax and library behavior (pathlib, scikit-learn, nilearn)
- Suggesting code organization and refactoring (e.g. module structure, save/load utilities)
- Drafting boilerplate functions (e.g. directory-saving helpers, result-aggregation functions, plotting functions)
- Assisting with outlining markdown file documentations (such as this one)
- Generating print statements to log where we are during code execution

Comments in the code files specify the use of AI.

## Dataset

**ABIDE Preprocessed Connectomes Project (PCP)**
- http://preprocessed-connectomes-project.org/abide/ — dataset overview: how the ABIDE data was
  collected and preprocessed.
- http://preprocessed-connectomes-project.org/abide/Pipelines.html — details on the available
  preprocessing pipelines; also used to manually obtain the CC200 atlas file (see note below).
- https://comet-toolbox.readthedocs.io/en/latest/sections/notebooks/example_mv_abide.html — example
  workflow using ABIDE data for connectivity-based classification.

**Side Note:** The CC200 atlas file (`data/atlases/cc200_roi_atlas.nii.gz`) was downloaded manually from
the PCP Pipelines page above, because nilearn's automatic fetcher for this atlas was unreachable due
to an SSL issue on the host's end.

## Libraries & Tools

**nilearn** — used for loading preprocessed ABIDE data, fetching atlases, building functional
connectivity matrices, extracting features, and plotting brain images.
- https://nilearn.github.io/dev/modules/description/ABIDE_pcp.html
- https://nilearn.github.io/dev/modules/datasets.html
- https://nilearn.github.io/dev/modules/generated/nilearn.datasets.fetch_abide_pcp.html
- https://nilearn.github.io/dev/modules/generated/nilearn.datasets.fetch_atlas_aal.html
- https://nilearn.github.io/dev/modules/plotting.html
- https://nilearn.github.io/dev/modules/generated/nilearn.plotting.plot_roi.html
- https://nilearn.github.io/dev/modules/generated/nilearn.plotting.plot_stat_map.html
- https://nilearn.github.io/dev/modules/connectome.html

## Domain References

Background reading used to understand the clinical and methodological context of this project:
- ["Promises, Pitfalls, and Basic Guidelines for Applying ML Classifiers to Psychiatric Imaging Data"](https://www.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2016.00177/full
) — Kassraian-Fard et al. (2016)
- ["Standardizing Human Brain Parcellations"](https://www.nature.com/articles/s41597-021-00849-3) — Lawrence et al. (2021)
- ["Correlation Analysis"](https://w.mriquestions.com/correlation-analysis.html) — A.D. Elster, mriquestions.com
- ["neuroparc"](https://github.com/neurodata/neuroparc) — NeuroData

## Code Adapted From Course Materials

- `HW4 1-Recognition.ipynb` — the training loop structure (`train_classifier`) in this project was
  adapted from this assignment notebook (same early-stopping pattern, per-epoch loss/accuracy
  tracking, and device-aware model/data placement).