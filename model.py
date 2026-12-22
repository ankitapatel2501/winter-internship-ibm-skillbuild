"""PyTorch Deep Learning model and Dataset definitions for heart disease classification."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


class TabularDataset(Dataset):
    """PyTorch Dataset wrapping preprocessed dense numpy features and binary labels."""

    def __init__(self, features: np.ndarray, labels: np.ndarray | None = None) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = (
            torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
            if labels is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        if self.labels is None:
            return self.features[idx]
        return self.features[idx], self.labels[idx]


class HeartDiseaseMLP(nn.Module):
    """Regularized Multi-Layer Perceptron for tabular binary classification.

    Uses LayerNorm (safe for any batch size, including single-sample inference),
    SiLU activations, Dropout regularization, and outputs raw logits for numerical
    stability with BCEWithLogitsLoss.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        dropout_rates: Sequence[float] = (0.30, 0.25),
    ) -> None:
        super().__init__()
        if len(hidden_dims) != len(dropout_rates):
            raise ValueError("hidden_dims and dropout_rates must have the same length.")

        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.dropout_rates = list(dropout_rates)

        layers: list[nn.Module] = []
        in_features = input_dim
        for out_features, drop_p in zip(self.hidden_dims, self.dropout_rates):
            layers.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.LayerNorm(out_features),
                    nn.SiLU(),
                    nn.Dropout(p=drop_p),
                ]
            )
            in_features = out_features

        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize Linear weights cleanly for SiLU/ReLU-family MLPs."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized logits of shape (batch_size, 1)."""
        return self.network(x)

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return predicted positive-class probabilities in [0, 1]."""
        self.eval()
        logits = self.forward(x)
        return torch.sigmoid(logits).squeeze(-1)
