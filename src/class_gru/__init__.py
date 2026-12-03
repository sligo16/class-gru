"""CLASS-GRU magnetic trajectory forecasting."""

from .model import IncrementalGRU
from .training import train_batch

__all__ = ["IncrementalGRU", "train_batch"]
