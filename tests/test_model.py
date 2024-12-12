"""Tests for the Transformer model and config."""

import torch

from transformer_encoder.config import Config
from transformer_encoder.model import TransformerModel, build_model


def test_forward_output_shape():
    model = TransformerModel(
        input_dim=3,
        output_dim=1,
        time_window=20,
        nhead=4,
        num_layers=2,
        d_model=32,
        dim_feedforward=64,
        dropout=0.1,
    )
    x = torch.randn(8, 20, 3)  # [batch, time_window, input_dim]
    assert model(x).shape == (8, 1)


def test_build_model_from_config():
    cfg = Config(d_model=32, nhead=4, num_layers=1, dim_feedforward=64)
    model = build_model(cfg)
    x = torch.randn(5, cfg.time_window, cfg.input_dim)
    assert model(x).shape == (5, cfg.output_dim)


def test_config_defaults():
    cfg = Config()
    assert cfg.input_dim == 3
    assert cfg.output_dim == 1
    assert cfg.time_window == 20
