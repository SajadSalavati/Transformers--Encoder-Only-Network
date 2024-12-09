"""Autoregressive inference for the Transformer encoder forecaster."""

from __future__ import annotations

import numpy as np
import torch

from .data import Scalers
from .model import TransformerModel


def autoregressive_predict(
    model: TransformerModel,
    x_test: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Roll the model forward, feeding each prediction back as the last input feature.

    Matches the prototype: the previous prediction overwrites the last Nusselt entry of
    the next window before predicting the following step.
    """
    model.eval()
    predictions = []
    with torch.no_grad():
        x = x_test[0:1, :, :].to(device)
        current = model(x)
        for i in range(1, x_test.shape[0]):
            predictions.append(current)
            x = x_test[i : i + 1, :, :].clone().to(device)
            x[-1, -1, -1] = current
            current = model(x)

    return torch.stack(predictions).detach().cpu().numpy().flatten()


def inverse_scale(predictions: np.ndarray, scalers: Scalers) -> np.ndarray:
    """Map scaled predictions back to physical units."""
    return scalers.output_scaler.inverse_transform(predictions.reshape(-1, 1))
