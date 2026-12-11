"""
fetches the full ABIDE dataset (only using CC200 derivative)
"""

from pathlib import Path
from nilearn import datasets

ROOT_DIR = Path.cwd()
DEFAULT_DATA_DIR = ROOT_DIR / "data" / "raw"

def load_abide(n_subjects=None, quality_checked=True, data_dir=DEFAULT_DATA_DIR, verbose=0):
    data = datasets.fetch_abide_pcp(
        derivatives=["rois_cc200"],
        n_subjects=n_subjects,
        quality_checked=quality_checked, 
    )
    return data

if __name__ == "__main__":
    data = load_abide_data()
    print(f"Fetched {len(data.rois_cc200)} subjects")
    print(data.phenotypic["DX_GROUP"].value_counts())