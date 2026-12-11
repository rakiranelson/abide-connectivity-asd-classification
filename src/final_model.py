import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

from train import device
from data.load_data import load_abide
from preprocessing import clean_abide_data
from connectivity import compute_connectivity_matrices
from features import extract_features
from split_data import get_stratified_fold_indices, get_selected_time_series_data
from models import CustomMLP

BEST_LR = 0.001
BEST_BATCH_SIZE = 32
BEST_NUM_EPOCHS = 5
EMPHASIZE_CORR = False
USE_TANH = False
CONNECTIVITY_KIND = "tangent"


def train_final_model(
    model_class,
    phenotypic,
    time_series,
    num_epochs=BEST_NUM_EPOCHS,
    lr=BEST_LR,
    batch_size=BEST_BATCH_SIZE,
    emphasize_corr=EMPHASIZE_CORR,
    use_tanh=USE_TANH,
    connectivity_kind=CONNECTIVITY_KIND,
    device=torch.device("cpu"),
    **model_kwargs,
):
    """
    Train one model on ALL the data
    """
    torch.manual_seed(2026)

    matrices, conn = compute_connectivity_matrices(time_series, kind=connectivity_kind)
    X = extract_features(matrices, emphasize_corr=emphasize_corr)
    y = (phenotypic["DX_GROUP"] - 1).values

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = model_class(n_features=X.shape[1], **model_kwargs).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # similar to train_classifier() function in train.py without wasting computational resources
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        num_batches = 0

        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            predicted = model(features)
            loss = criterion(predicted, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        epoch_loss = epoch_loss / num_batches
        print(f" Epoch {epoch + 1}: training loss={epoch_loss:.4f}")

    return model


def save_model(model, model_name, save_dir="models"):
    # AI assisted with this

    out_dir = Path(save_dir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    print(f"Saved model to {out_dir / 'model.pt'}")


if __name__ == "__main__":
    print("Script started.")
    data = load_abide()
    time_series, phenotypic = clean_abide_data(data)

    model = train_final_model(
        CustomMLP,
        phenotypic,
        time_series,
        lr=BEST_LR,
        batch_size=BEST_BATCH_SIZE,
        num_epochs=BEST_NUM_EPOCHS,
        emphasize_corr=EMPHASIZE_CORR,
        use_tanh=USE_TANH,
        connectivity_kind=CONNECTIVITY_KIND,
        device=device,
    )
    save_model(model, model_name="CustomMLP_final")
