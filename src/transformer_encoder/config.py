"""Central configuration for the Transformer encoder forecaster.

A single :class:`Config` dataclass replaces the constants that were scattered through
the original script (window length, split ratio, model dimensions, optimizer settings).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    # --- data ---------------------------------------------------------
    data_path: str = "data/data2_complete.xlsx"
    time_window: int = 20
    test_split: float = 0.5
    # The prototype capped the training set at 9600 samples; keep it optional.
    train_limit: int | None = 9600

    # --- optimization -------------------------------------------------
    batch_size: int = 200
    num_epochs: int = 1000
    learning_rate: float = 1.0e-5

    # --- model --------------------------------------------------------
    input_dim: int = 3
    output_dim: int = 1
    d_model: int = 128
    nhead: int = 8
    num_layers: int = 6
    dim_feedforward: int = 512
    dropout: float = 0.2

    # --- outputs ------------------------------------------------------
    checkpoint_path: str = "models/encoder_model.pth"
