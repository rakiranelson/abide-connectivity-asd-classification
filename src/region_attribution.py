"""
Gradient-based feature attribution ("Grad-CAM equivalent" for the MLP).

Computes a gradient x input attribution score per CC200 region and saves it
to results/region_attribution/<model_name>.csv. Plotting is done separately
in notebooks/region_attribution_plot.ipynb -- this script only computes.
"""
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from load_data import load_abide
from preprocessing import clean_abide_data
from connectivity import compute_connectivity_matrices
from features import extract_features
from models import CustomMLP

# Winning design configurations
EMPHASIZE_CORR = False
USE_TANH = False
CONNECTIVITY_KIND = "tangent"

MODEL_PATH = "models/CustomMLP_final/model.pt"
N_REGIONS = 200  # CC200 has regions


def load_trained_model(model_path, n_features, device=torch.device("cpu"), **model_kwargs):
    model = CustomMLP(n_features=n_features, **model_kwargs)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    
    return model


def compute_region_attribution(model, X, 
                               target_class=None, 
                               device=torch.device("cpu")
    ):
    """
    Returns a N_REGIONS length array summed |gradient * input| attribution for each region
    
    Ask AI to help me compute the feature attribution for subjects of a predicted class
    """
    model.eval()
    
    if target_class is not None: # filter for just subjects from the target class
        with torch.no_grad():
            all_features = torch.tensor(X, dtype=torch.float32, device=device)
            predicted_classes = model(all_features).argmax(dim=1)
            
        mask = (predicted_classes == target_class).numpy()
        assert mask.sum() > 0, f"No subjects were predicted as class {target_class}."
        X = X[mask]
        
    # compute the gradient of the logits with respect to the input
    features = torch.tensor(X, dtype=torch.float32, device=device, requires_grad=True)

    model.zero_grad()
    logits = model(features)
    selected_logits = logits.max(dim=1).values
    selected_logits.sum().backward()

    attribution_per_feature = (features.grad * features).abs().mean(dim=0).detach().cpu().numpy()

    # map each feature index back to its (row, col) region pair.
    rows, cols = np.tril_indices(N_REGIONS, k=-1)

    region_attribution = np.zeros(N_REGIONS)
    for value, i, j in zip(attribution_per_feature, rows, cols):
        region_attribution[i] += value
        region_attribution[j] += value

    return region_attribution


def save_region_attribution(region_attribution, model_name, save_dir="results/region_attribution"):
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({
        "region_index": np.arange(len(region_attribution)),
        "attribution": region_attribution,
    })
    df.to_csv(out_dir / f"{model_name}.csv", index=False)


if __name__ == "__main__":  
    print("Script started.")
    print("Loading ABIDE data...")
    data = load_abide()
    time_series, phenotypic = clean_abide_data(data)
    print(f"{len(time_series)} subjects ready.")
    
    target_classes = [None, 0, 1]
    target_labels = ["all", "asd", "control"]
    
    matrices, conn = compute_connectivity_matrices(time_series, kind=CONNECTIVITY_KIND)
    X = extract_features(matrices, emphasize_corr=EMPHASIZE_CORR)
    n_features = X.shape[1]
    
    for tc, label in zip(target_classes, target_labels):
        print(f"Computing region attribution for {label} class...")
        MODEL_NAME = f"CustomMLP_final_{label}" 
        model = load_trained_model(MODEL_PATH, n_features=n_features, use_tanh=USE_TANH)
        
        region_attribution = compute_region_attribution(model, X, tc)
        save_region_attribution(region_attribution, model_name=MODEL_NAME)
                                
    print(f"DONE COMPUTING REGION ATTRIBUTIONS.")
        
        

