"""
Builds a connectivity matrix per subject from their region time series, using nilearn's ConnectivityMeasure (correlation or tangent-space).
"""

from nilearn.connectome import ConnectivityMeasure

def compute_connectivity(time_series, kind="correlation"):
    conn = ConnectivityMeasure(kind=kind)
    matrices = conn.fit_transform(time_series)
    return matrices

def compute_connectivity_matrices(time_series, kind="correlation", conn=None):
    
    if conn is None: 
        conn = ConnectivityMeasure(kind=kind) # make ConnectivityMeasure obj to fit + transform
        matrices = conn.fit_transform(time_series)
    else:
        matrices = conn.transform(time_series)

    return matrices, conn


if __name__ == "__main__":
    from load_data import load_abide
    from preprocessing import clean_abide_data

    data = load_abide(n_subjects=40)
    time_series, phenotypic = clean_abide_data(data)

    matrices, conn = compute_connectivity_matrices(time_series, kind="correlation")
    print(f"Built {matrices.shape[0]} matrices of shape {matrices.shape[1:]}")