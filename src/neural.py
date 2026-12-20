"""The Stage 3 neural network for cancellation risk (importable so the API or tests could reuse it)."""
import torch
from torch import nn


class CancelMLP(nn.Module):
    """input -> 64 -> BatchNorm -> ReLU -> 32 -> BatchNorm -> ReLU -> 1 logit."""

    def __init__(self, n_inputs):
        super().__init__()
        self.fc1 = nn.Linear(n_inputs, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)          # output layer: no batch norm, no ReLU
        self.relu = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")   # He initialisation
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))  # batch norm BEFORE the activation
        x = self.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)         # raw logit; the sigmoid lives inside the loss


def param_count_formula(n_inputs):
    """Linear layers: inputs*outputs + biases; batch norm: one scale and one shift per unit."""
    linear = (n_inputs * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    batchnorm = 2 * 64 + 2 * 32
    return linear + batchnorm
