"""
Turns each subject's connectivity matrix into a flat feature vector a model can actually take as input. It can optionally make the strong correlation stand out more, while diminishing the weaker signals

Uses nilearn.connectome.sym_matrix_to_vec https://nilearn.github.io/dev/modules/connectome.html
"""

import numpy as np
from nilearn.connectome import sym_matrix_to_vec


def extract_features(matrices, discard_diagonal=True, emphasize_corr=False):
    features = sym_matrix_to_vec(
        matrices, discard_diagonal=discard_diagonal
    )  # returns the flattened lower triangular part of an array

    if emphasize_corr:
        features = np.sign(features) * features**2

    return features


if __name__ == "__main__":
    from data.load_data import load_abide
    from preprocessing import clean_abide_data
    from connectivity import compute_connectivity_matrices

    data = load_abide(n_subjects=40)
    time_series, phenotypic = clean_abide_data(data)
    matrices, conn = compute_connectivity_matrices(time_series, kind="correlation")

    features = extract_features(matrices, emphasize_corr=True)
    print(f"Features shape: {features.shape}")
