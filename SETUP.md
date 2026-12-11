# Setup

## Requirements

- Developed and tested with Python 3.11 (likely works with other 3.x versions, but that hasn't been tested)
- Internet access on first run.
  > The ABIDE dataset downloads automatically the first time you run any of the pipeline scripts (see [README Quick Start](README.md#quick-start)), so the first run will take longer than subsequent ones

## 1. Clone and install dependencies

```bash
git clone https://github.com/rakiranelson/abide-cnnectivity-asd-classification.git
cd abide-cnnectivity-asd-classification

python3 -m venv venv
source venv/bin/activate   # venv\Scripts\activate on Windows

pip install -r requirements.txt
```

> Key dependencies: `torch`, `nilearn`, `nibabel`, `numpy`, `pandas`,
`scikit-learn`, `matplotlib`, `jupyter`.

## 2. GPU notes

This project runs on either CPU or GPU via `torch`. If you're on a GPU that isn't supported by the installed PyTorch build and get a `torch.AcceleratorError: no kernel image
is available` error, force CPU mode instead by running:

```bash
CUDA_VISIBLE_DEVICES="" python3 <the_script>.py
```

## (Optional) Running the `exploration.ipynb` and `region_attribution.ipynb` notebooks

[exploration.ipynb](../notebooks/exploration.ipynb) is not part of the training/classification
pipeline. It's exploratory analysis used to decide on CC200 over AAL as the
parcellation atlas. The CC200 ROI atlas needed to run this (and
[region_attribution_plots.ipynb](../notebooks/region_attribution_plots.ipynb))
is already included in the repo at `data/atlases/cc200_roi_atlas.nii.gz`, so
no extra setup is needed.