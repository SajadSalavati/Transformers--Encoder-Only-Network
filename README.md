# Transformer Encoder-Only Network for Time-Series Forecasting

[![CI](https://github.com/SajadSalavati/Transformers--Encoder-Only-Network/actions/workflows/ci.yml/badge.svg)](https://github.com/SajadSalavati/Transformers--Encoder-Only-Network/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-000000.svg)](https://github.com/astral-sh/ruff)

An **encoder-only Transformer** (PyTorch) that forecasts a thermal–fluid signal — the
**Nusselt number** — from a short history of `(time, velocity, Nusselt)` observations.
A sliding window of measurements is encoded by a stack of self-attention layers and
mapped to the next-step value; predictions can then be rolled forward autoregressively.

---

## How it works

```
 window of measurements            Transformer encoder                next-step value
 [time, velocity, Nusselt] × T  ──▶  self-attention × N layers  ──▶  Nusselt(T+1)
```

1. **Load & scale** — read the series, min-max scale inputs and target to `[0, 1]`.
2. **Window** — slide a length-`T` window; each window predicts the value one step ahead.
3. **Encode** — a linear projection lifts 3 features to `d_model`; `TransformerEncoder`
   layers attend across the window; a linear head produces the scalar output.
4. **Forecast** — at inference the model is rolled forward, feeding each prediction back
   in as the most recent input.

---

## Repository structure

```
.
├── src/transformer_encoder/
│   ├── config.py     # Config dataclass (window, split, model dims, optimizer)
│   ├── data.py       # Excel/CSV loading, scaling, windowing, chronological split
│   ├── model.py      # encoder-only TransformerModel
│   ├── train.py      # training loop + checkpointing
│   ├── infer.py      # autoregressive prediction + inverse scaling
│   ├── plots.py      # prediction-vs-actual plot
│   └── cli.py        # command-line entry point
├── data/             # dataset + data guide
├── tests/            # pytest unit tests (synthetic data, no downloads)
├── pyproject.toml    # packaging + ruff + pytest config
├── requirements.txt
└── .github/workflows/ci.yml
```

> The original single-file prototype is preserved on the [`original`](https://github.com/SajadSalavati/Transformers--Encoder-Only-Network/tree/original)
> branch, so the refactor from research script to package is visible in the history.

---

## Installation

```bash
git clone https://github.com/SajadSalavati/Transformers--Encoder-Only-Network.git
cd Transformers--Encoder-Only-Network

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```bash
# Train, then run autoregressive inference (uses data/data2_complete.xlsx by default)
transformer-encoder --epochs 1000

# Quick CPU smoke run
transformer-encoder --epochs 5 --cpu

# Custom dataset / batch size
transformer-encoder --data path/to/series.xlsx --batch-size 128
```

From Python:

```python
import torch
from transformer_encoder.config import Config
from transformer_encoder.data import load_arrays, scale, make_sequences, split
from transformer_encoder.model import build_model

cfg = Config()
inputs, outputs = load_arrays(cfg.data_path)
ins, outs, scalers = scale(inputs, outputs)
x, y = make_sequences(ins, outs, cfg.time_window)
x_train, y_train, x_test, y_test = split(x, y, cfg.test_split, cfg.train_limit)
model = build_model(cfg)
```

## Model configuration

Defaults (see `config.py`) mirror the original experiment:

| Parameter | Value | | Parameter | Value |
| --- | --- | --- | --- | --- |
| `time_window` | 20 | | `d_model` | 128 |
| `test_split` | 0.5 | | `nhead` | 8 |
| `batch_size` | 200 | | `num_layers` | 6 |
| `num_epochs` | 1000 | | `dim_feedforward` | 512 |
| `learning_rate` | 1e-5 | | `dropout` | 0.2 |

## Development

```bash
ruff check .     # lint + import sorting
pytest           # unit tests
```

## License

Released under the MIT License.
