"""The Transformer encoder-only regression model."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import Config


class TransformerModel(nn.Module):
    """Encoder-only Transformer mapping a window of features to a single value.

    A linear projection lifts the 3 input features to ``d_model``; a stack of
    ``TransformerEncoderLayer`` processes the sequence; the flattened output is mapped
    to ``output_dim`` by a final linear layer. Architecture matches the prototype.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        time_window: int,
        nhead: int,
        num_layers: int,
        d_model: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.time_window = time_window

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.input_fc = nn.Linear(input_dim, d_model)
        self.output_fc = nn.Linear(time_window * d_model, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, time_window, input_dim]
        x = self.input_fc(x)            # [batch, time_window, d_model]
        batch = len(x)
        x = x.transpose(0, 1)           # [time_window, batch, d_model]
        x = self.transformer_encoder(x)
        x = x.transpose(0, 1)           # [batch, time_window, d_model]
        x = x.reshape(batch, -1)        # [batch, time_window * d_model]
        return self.output_fc(x)        # [batch, output_dim]


def build_model(config: Config) -> TransformerModel:
    """Instantiate :class:`TransformerModel` from a :class:`Config`."""
    return TransformerModel(
        input_dim=config.input_dim,
        output_dim=config.output_dim,
        time_window=config.time_window,
        nhead=config.nhead,
        num_layers=config.num_layers,
        d_model=config.d_model,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
    )
