"""Plotting helpers."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt


def plot_prediction(prediction: np.ndarray, actual: np.ndarray, save_path: str | None = None):
    """Overlay the model prediction against the ground-truth signal."""
    fig, ax = plt.subplots()
    ax.plot(prediction, label="NN Prediction")
    ax.plot(actual, label="Actual Data")
    ax.set_title("Prediction vs. Actual")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig, ax
