"""Training loop for the Transformer encoder forecaster."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.optim as optim

from .config import Config
from .model import TransformerModel


def resolve_device(prefer_cpu: bool = False) -> torch.device:
    if prefer_cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(
    model: TransformerModel,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    config: Config,
    device: torch.device,
    verbose: bool = True,
) -> tuple[TransformerModel, list[float], list[float]]:
    """Train with Adam + MSE, mini-batching over the training set.

    Returns the trained model and the per-epoch train/test loss histories, and saves a
    checkpoint (model + optimizer + epoch) to ``config.checkpoint_path``.
    """
    model = model.to(device)
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_test, y_test = x_test.to(device), y_test.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    train_losses: list[float] = []
    test_losses: list[float] = []

    for epoch in range(config.num_epochs):
        model.train()
        running_loss = 0.0
        for i in range(0, x_train.shape[0], config.batch_size):
            optimizer.zero_grad()
            batch_x = x_train[i : i + config.batch_size]
            batch_y = y_train[i : i + config.batch_size]
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_x.size(0)

        epoch_loss = running_loss / x_train.shape[0]
        train_losses.append(epoch_loss)

        model.eval()
        with torch.no_grad():
            test_loss = criterion(model(x_test), y_test).item()
        test_losses.append(test_loss)

        if verbose:
            print(
                f"Epoch [{epoch + 1}/{config.num_epochs}], "
                f"Loss Train: {epoch_loss:.4f}, Loss Test: {test_loss:.4f}"
            )

    _save_checkpoint(model, optimizer, config)
    return model, train_losses, test_losses


def _save_checkpoint(model: TransformerModel, optimizer: optim.Optimizer, config: Config) -> None:
    os.makedirs(os.path.dirname(config.checkpoint_path) or ".", exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": config.num_epochs,
        },
        config.checkpoint_path,
    )
