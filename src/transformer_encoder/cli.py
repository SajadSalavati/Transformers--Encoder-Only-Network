"""Command-line entry point.

Examples
--------
    # Train and then run autoregressive inference
    python -m transformer_encoder.cli --data data/data2_complete.xlsx --epochs 1000

    # Quick smoke run on CPU with few epochs
    python -m transformer_encoder.cli --epochs 5 --cpu
"""

from __future__ import annotations

import argparse

import torch

from .config import Config
from .data import load_arrays, make_sequences, scale, split
from .infer import autoregressive_predict, inverse_scale
from .model import build_model
from .train import resolve_device, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transformer-encoder",
        description="Transformer encoder-only time-series forecaster.",
    )
    parser.add_argument("--data", default=None, help="Path to the dataset (.xlsx or .csv).")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config = Config()
    if args.data is not None:
        config.data_path = args.data
    if args.epochs is not None:
        config.num_epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size

    inputs, outputs = load_arrays(config.data_path)
    inputs_scaled, outputs_scaled, scalers = scale(inputs, outputs)
    total_x, total_y = make_sequences(inputs_scaled, outputs_scaled, config.time_window)
    x_train, y_train, x_test, y_test = split(
        total_x, total_y, config.test_split, config.train_limit
    )

    to_tensor = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    device = resolve_device(prefer_cpu=args.cpu)
    print(f"Training on {device} ({config.num_epochs} epochs)")

    model = build_model(config)
    model, _, _ = train_model(
        model,
        to_tensor(x_train),
        to_tensor(y_train),
        to_tensor(x_test),
        to_tensor(y_test),
        config,
        device,
    )

    prediction = autoregressive_predict(model, to_tensor(x_test), device)
    prediction = inverse_scale(prediction, scalers)
    print(f"Produced {prediction.shape[0]} autoregressive predictions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
