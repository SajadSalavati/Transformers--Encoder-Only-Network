"""Transformer encoder-only network for time-series forecasting.

Predicts a Nusselt-number signal from ``(time, velocity, Nusselt)`` inputs using a
stack of Transformer encoder layers. The original single-file prototype
(``EncoderOnly.py``, preserved on the ``original`` branch) is refactored here into a
small, testable, configuration-driven package.
"""

from .config import Config

__all__ = ["Config"]
__version__ = "0.1.0"
