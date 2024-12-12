"""Tests for data scaling, windowing and splitting (synthetic, no file needed)."""

import numpy as np

from transformer_encoder.data import make_sequences, scale, split


def test_scale_to_unit_range():
    rng = np.random.default_rng(0)
    inputs = rng.standard_normal((100, 3))
    outputs = rng.standard_normal((100, 1))
    ins, outs, scalers = scale(inputs, outputs)
    assert ins.min() >= -1e-9 and ins.max() <= 1 + 1e-9
    assert outs.min() >= -1e-9 and outs.max() <= 1 + 1e-9
    # inverse transform recovers the original outputs
    assert np.allclose(scalers.output_scaler.inverse_transform(outs), outputs)


def test_make_sequences_shapes_and_target_offset():
    n, tw = 50, 20
    ins = np.arange(n * 3).reshape(n, 3).astype(float)
    outs = np.arange(n).reshape(n, 1).astype(float)
    x, y = make_sequences(ins, outs, tw)
    assert x.shape == (n - tw - 1, tw, 3)
    assert y.shape == (n - tw - 1, 1)
    # first target is one step past the first window
    assert y[0, 0] == outs[tw + 1, 0]


def test_split_and_train_limit():
    x = np.arange(80 * 20 * 3).reshape(80, 20, 3).astype(float)
    y = np.arange(80).reshape(80, 1).astype(float)
    xtr, ytr, xte, yte = split(x, y, test_split=0.5, train_limit=10)
    assert xtr.shape[0] == 10          # capped
    assert xte.shape[0] == 40          # second half
    assert np.array_equal(xte[0], x[40])
