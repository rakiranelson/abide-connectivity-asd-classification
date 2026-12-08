"""
load → clean → build connectivity matrices → extract features → train/test split → train baseline model + your PyTorch model → evaluate.

Cross-validated training and evaluation. Mirrors the train_classifier()
pattern from the course MLP assignment: same early-stopping loop, same
per-epoch loss/accuracy tracking, same device-aware model/data placement.
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from load_data import load_abide
from preprocessing import clean_abide_data
from connectivity import compute_connectivity_matrices
from features import extract_features
from split_data import get_stratified_fold_indices, get_selected_time_series_data
from plot import plot_training_curves
from models import BaselineLinear, CustomMLP


# Check GPU availability, fall back to CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

from sklearn.metrics import precision_score, recall_score, f1_score

def compute_metrics(model, val_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for features, labels in val_loader:
            features, labels = features.to(device), labels.to(device)
            preds = model(features).argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return {
        "precision": precision_score(all_labels, all_preds),
        "recall": recall_score(all_labels, all_preds),
        "f1": f1_score(all_labels, all_preds),
    }

def train_classifier(model_class, X_train, y_train, X_val, y_val,
                      num_epochs=50, patience=3, lr=0.001, batch_size=32, 
                      device=torch.device('cpu'), **model_kwargs):
    """
    Train model_class on (X_train, y_train), evaluate on (X_val, y_val)
    """
    torch.manual_seed(2026)
    
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    train_losses = []
    val_accuracies = []

    best_val_acc = 0
    num_strikes = 0
    current_epoch = 0

    model = model_class(**model_kwargs).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    start_time = time.time()

    for epoch in range(num_epochs):
        current_epoch += 1

        # training
        model.train()
        epoch_loss = 0
        num_batches = 0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            predicted = model(features)
            loss = criterion(predicted, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0) # gradient clipping
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        epoch_loss = epoch_loss / num_batches
        train_losses.append(epoch_loss)

        # validation
        model.eval()
        num_correct = 0
        num_total = len(val_loader.dataset)

        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.to(device)

                predicted_proba = model(features)
                predicted_values = predicted_proba.argmax(dim=1)
                num_correct += (predicted_values == labels).sum().item()

        val_acc = num_correct / num_total
        val_accuracies.append(val_acc)

        print(f" Epoch {current_epoch}: training loss={epoch_loss:.4f}, validation accuracy={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            num_strikes = 0
        else:
            num_strikes += 1

        if num_strikes == patience:
            print(f"Early stopping at epoch {current_epoch}")
            break

    end_time = time.time()
    total_time = end_time - start_time
    avg_time_per_epoch = total_time / current_epoch
    
    metrics = compute_metrics(model, val_loader, device)

    return train_losses, val_accuracies, best_val_acc, metrics, model.parameters(), avg_time_per_epoch, model

def run_cross_validation(model_class, phenotypic, time_series, n_splits=5,
                          num_epochs=50, patience=3, lr=0.001, batch_size=32, emphasize_corr=False,
                          device=torch.device('cpu'), **model_kwargs):
    """
    Run stratified k-fold cross-validation for a given model class and
    hyperparameters
    """
    folds = get_stratified_fold_indices(phenotypic, n_splits=n_splits)
    fold_accuracies = []
    fold_metrics = []

    for fold_num, (train_idx, val_idx) in enumerate(folds):
        print(f"\n=== Fold {fold_num} ===")

        train_series, train_pheno = get_selected_time_series_data(time_series, phenotypic, train_idx)
        val_series, val_pheno = get_selected_time_series_data(time_series, phenotypic, val_idx)

        train_matrices, conn = compute_connectivity_matrices(train_series, kind="tangent")
        val_matrices, _ = compute_connectivity_matrices(val_series, conn=conn)

        X_train = extract_features(train_matrices, emphasize_corr=emphasize_corr)
        X_val = extract_features(val_matrices, emphasize_corr=emphasize_corr)
        y_train = (train_pheno["DX_GROUP"] - 1).values  # 0 = ASD
        y_val = (val_pheno["DX_GROUP"] - 1).values       #1 = control

        train_losses, val_accuracies, best_val_acc, metrics, _, _, _ = train_classifier(
            model_class,
            X_train, y_train, X_val, y_val,
            num_epochs=num_epochs, patience=patience, lr=lr, batch_size=batch_size,
            device=device,
            n_features=X_train.shape[1], # number of features ~19,000
            **model_kwargs,
        )

        print(f"Fold {fold_num} best validation accuracy: {best_val_acc:.4f}")
        print(f"Fold {fold_num} metrics: {metrics}")
        
        plot_training_curves(train_losses, 
                             val_accuracies, 
                             fold_num, model_name=model_class.__name__
        )
        fold_accuracies.append(best_val_acc)
        fold_metrics.append(metrics)
        
    
    fold_accuracies = np.array(fold_accuracies)
    print(f"\nFold accuracies: {fold_accuracies}")
    print(f"Mean accuracy: {fold_accuracies.mean():.4f} +/- {fold_accuracies.std():.4f}")

    return fold_accuracies, fold_metrics

def get_total_params(model_params):
    total_params = 0
    for p in model_params:
        total_params += p.numel()
    return total_params


if __name__ == "__main__":
    data = load_abide()
    time_series, phenotypic = clean_abide_data(data)
    
    fold_accuracies = run_cross_validation(
        BaselineLinear, phenotypic, time_series,
        n_splits=5, num_epochs=50, patience=3, lr=0.001, batch_size=32,
        device=device,
    )
    
    