from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from churn_prediction.models.metrics import ClassificationMetrics, evaluate_predictions


class ChurnMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, int] = (64, 32),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


@dataclass
class MLPTrainingResult:
    model: ChurnMLP
    metrics: ClassificationMetrics
    training_history: list[dict[str, float]]
    threshold: float = 0.5


def train_mlp(
    transformed_train,
    transformed_test,
    y_train: pd.Series,
    y_test: pd.Series,
    seed: int = 42,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    patience: int = 6,
) -> MLPTrainingResult:
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_train_tensor = _to_tensor(transformed_train)
    x_test_tensor = _to_tensor(transformed_test)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32)

    model = ChurnMLP(input_dim=x_train_tensor.shape[1])
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_loader = DataLoader(
        TensorDataset(x_train_tensor, y_train_tensor),
        batch_size=batch_size,
        shuffle=True,
    )

    history: list[dict[str, float]] = []
    best_state = None
    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        batch_losses: list[float] = []
        for batch_features, batch_target in train_loader:
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = loss_fn(logits, batch_target)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        validation_loss = _cross_validated_loss(x_train_tensor, y_train.to_numpy(), seed=seed)
        avg_train_loss = float(np.mean(batch_losses))
        history.append(
            {
                "epoch": float(epoch + 1),
                "train_loss": avg_train_loss,
                "validation_loss": validation_loss,
            }
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(x_test_tensor)).numpy()
    predictions = (probabilities >= 0.5).astype(int)
    metrics = evaluate_predictions(y_test.to_numpy(), predictions, probabilities)
    return MLPTrainingResult(model=model, metrics=metrics, training_history=history)


def _cross_validated_loss(features: torch.Tensor, target: np.ndarray, seed: int = 42) -> float:
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    fold_losses: list[float] = []
    loss_fn = nn.BCEWithLogitsLoss()

    features_np = features.numpy()
    for train_idx, valid_idx in splitter.split(features_np, target):
        model = ChurnMLP(input_dim=features.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        x_train = torch.tensor(features_np[train_idx], dtype=torch.float32)
        y_train = torch.tensor(target[train_idx], dtype=torch.float32)
        x_valid = torch.tensor(features_np[valid_idx], dtype=torch.float32)
        y_valid = torch.tensor(target[valid_idx], dtype=torch.float32)

        for _ in range(5):
            optimizer.zero_grad()
            loss = loss_fn(model(x_train), y_train)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            valid_loss = loss_fn(model(x_valid), y_valid).item()
        fold_losses.append(valid_loss)

    return float(np.mean(fold_losses))


def _to_tensor(matrix) -> torch.Tensor:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return torch.tensor(matrix, dtype=torch.float32)
