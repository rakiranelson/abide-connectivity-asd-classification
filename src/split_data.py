import numpy as np
from sklearn.model_selection import StratifiedKFold

def get_stratified_fold_indices(phenotypic, n_splits=5, random_state=2026, labels=None):
    """
    Returns a list of training and validation indices, one pair per fold

    """
    # I asked AI how to use StratifiedGroupKFold with mulitple groups 
    if labels is None:
        labels = phenotypic["DX_GROUP"].astype(str) + "_" + phenotypic["SITE_ID"].astype(str)
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    temp_array = np.zeros(len(phenotypic))
    
    splits = list(skf.split(temp_array, labels))
    return splits


def get_selected_time_series_data(time_series, phenotypic, indices):
    """
    Get training and validation data based on provided indices
    """
    selected_time_series = [time_series[i] for i in indices]
    selected_phenotypic = phenotypic.iloc[indices].reset_index(drop=True)
    
    return selected_time_series, selected_phenotypic