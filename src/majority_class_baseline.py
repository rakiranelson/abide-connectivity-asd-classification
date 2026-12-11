"""
majority-class baseline prediction model
"""

import numpy as np
import pandas as pd
from pathlib import Path

from data.load_data import load_abide
from preprocessing import clean_abide_data


def majority_class_baseline(y):
    n_asd = (y == 0).sum()
    n_control = (y == 1).sum()

    (
        print("ASD is the majority class")
        if n_asd > n_control
        else print("Control is the majority class")
    )

    accuracy = max(n_asd, n_control) / len(y)
    return accuracy


def save_majority_class_baseline(accuracy, save_dir="results/baseline"):
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([{"accuracy": accuracy}])
    out_path = out_dir / "majority_class.csv"
    df.to_csv(out_path, index=False)

    return df


if __name__ == "__main__":
    print("Loading ABIDE phenotypic data...")
    data = load_abide()
    _, phenotypic = clean_abide_data(data)
    y = (phenotypic["DX_GROUP"] - 1).values  # 0 = ASD, 1 = control

    accuracy = majority_class_baseline(y)

    print(f"Majority-class baseline accuracy: {accuracy:.4f}")

    save_majority_class_baseline(accuracy)
