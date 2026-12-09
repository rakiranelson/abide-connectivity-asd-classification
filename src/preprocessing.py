"""
Much of the preprocessing of the subjects raw data (the 3D structural scan [MRI] and the 4D time series [fMRI]) was cleaned and manipulated for motion correct, slice-timing correction, spatial normalization and more through the Preprocessed Connectomes Project.

This module that the data is clean for computing the connectivity matrix.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

ROOT_DIR = Path.cwd()
DEFAULT_DATA_DIR = ROOT_DIR / "data" / "processed"

def save_cleaned_data(time_series, phenotypic, save_dir=DEFAULT_DATA_DIR):
    # Ask AI help draft a function to save a cleaned dataset
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(time_series, save_dir / "time_series.joblib")
    phenotypic.to_csv(save_dir / "phenotypic.csv", index=False)

def load_cleaned_data(save_dir):
    # Ask AI help draft a function to load saved data
        
    save_dir = Path(save_dir)
    time_series = joblib.load(save_dir / "time_series.joblib")
    phenotypic = pd.read_csv(save_dir / "phenotypic.csv")
    
    return time_series, phenotypic

def clean_abide_data(data):
    """
    Filter out subjects with missing (NaN) values in their region time series
    """
    assert len(data.rois_cc200) == len(data.phenotypic), (
        f"Data Mismatch: {len(data.rois_cc200)} time series but {len(data.phenotypic)} phenotypic rows."
    )
    
    phenotypic = data.phenotypic.reset_index(drop=True)
    
    keep_indices = [
        i for i in range(len(data.rois_cc200))
        if not np.isnan(data.rois_cc200[i]).any()
    ]
    
    time_series = [data.rois_cc200[i] for i in keep_indices]
    phenotypic = phenotypic.iloc[keep_indices].reset_index(drop=True)

    return time_series, phenotypic


def report_dx_group_balance(phenotypic):
    """
    Print dataset group balance and a cross-tab of site vs. diagnosis group, so site imbalance is visible and can be accounted for later
    """
    print(phenotypic["DX_GROUP"].value_counts())
    
    # AI helped me find the syntax to make the crosstab using pandas
    crosstab = pd.crosstab(phenotypic["SITE_ID"], phenotypic["DX_GROUP"])
    print(crosstab)
    
def verify_region_counts(time_series):
    """
    confirm every subject's time series has the same number of regions (columns)
    """
    distinct_region_counts = {subject.shape[1] for subject in time_series}
    assert len(distinct_region_counts) == 1, f"{distinct_region_counts} distinct region counts. Should be 1."
    
    
if __name__ == "__main__":
    from load_data import load_abide

    data = load_abide(n_subjects=40)
    time_series, phenotypic = clean_abide_data(data)
    
    report_dx_group_balance(phenotypic)
    verify_region_counts(time_series)