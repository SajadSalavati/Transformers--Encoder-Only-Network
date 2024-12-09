"""Data loading, scaling and sequence-windowing.

Mirrors the preprocessing of the original script but as reusable functions, and reads
either an Excel or CSV source (the prototype pointed at a ``.csv`` while the shipped
dataset is an ``.xlsx``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


COLUMNS = ["time", "velocity", "nusselt"]


def load_dataframe(path: str) -> pd.DataFrame:
    """Read the dataset from ``.xlsx``/``.xls`` or ``.csv``.

    For the shipped workbook the full series lives on the ``Sheet1`` tab (the first tab
    is only a small sample), so that sheet is preferred when present.
    """
    if path.lower().endswith((".xlsx", ".xls")):
        sheets = pd.ExcelFile(path).sheet_names
        sheet = "Sheet1" if "Sheet1" in sheets else 0
        return pd.read_excel(path, sheet_name=sheet, header=0)
    return pd.read_csv(path, header=0)


def load_arrays(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(inputs, outputs)``.

    Columns are, by position: time, velocity, Nusselt. Non-numeric rows (e.g. trailing
    ``Max``/``Min`` summary rows in the workbook) are coerced to NaN and dropped. Inputs
    stack all three columns; the target is the Nusselt column.
    """
    df = load_dataframe(path).iloc[:, :3]
    df.columns = COLUMNS
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)

    time = df["time"].to_numpy().reshape(-1, 1)
    v = df["velocity"].to_numpy().reshape(-1, 1)
    nu = df["nusselt"].to_numpy().reshape(-1, 1)
    inputs = np.concatenate((time, v, nu), axis=1)
    outputs = nu
    return inputs, outputs


@dataclass
class Scalers:
    """Fitted input/output min-max scalers (kept to invert predictions)."""

    input_scaler: MinMaxScaler
    output_scaler: MinMaxScaler


def scale(inputs: np.ndarray, outputs: np.ndarray) -> tuple[np.ndarray, np.ndarray, Scalers]:
    """Min-max scale inputs and outputs to ``[0, 1]``."""
    input_scaler = MinMaxScaler(feature_range=(0, 1))
    output_scaler = MinMaxScaler(feature_range=(0, 1))
    inputs_scaled = input_scaler.fit_transform(inputs)
    outputs_scaled = output_scaler.fit_transform(outputs)
    return inputs_scaled, outputs_scaled, Scalers(input_scaler, output_scaler)


def make_sequences(
    inputs_scaled: np.ndarray, outputs_scaled: np.ndarray, time_window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slide a window over time to build ``(sample, time_window, features)`` tensors.

    Window ``[i : i+time_window]`` predicts the target one step past the window
    (``i + time_window + 1``), matching the prototype.
    """
    x, y = [], []
    n = len(inputs_scaled)
    for i in range(0, n - time_window - 1):
        x.append(inputs_scaled[i : i + time_window, :])
        y.append(outputs_scaled[i + time_window + 1, 0])
    return np.array(x), np.array(y).reshape(-1, 1)


def split(
    total_x: np.ndarray,
    total_y: np.ndarray,
    test_split: float,
    train_limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chronological split; optionally cap the training set size."""
    n_train = int(test_split * total_x.shape[0])
    x_train = total_x[:n_train]
    y_train = total_y[:n_train]
    x_test = total_x[n_train:]
    y_test = total_y[n_train:]
    if train_limit is not None:
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    return x_train, y_train, x_test, y_test
