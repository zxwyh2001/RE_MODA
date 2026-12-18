"""Core augmentation algorithms.

This release publishes MODA (Motion-Drift Augmentation). The 5 baseline
augmentation methods live in `moda/core/baselines.py` and will be wired into
the public API in a later batch; they are kept import-safe here.
"""

from .moda import moda_augment, moda_augment_multi

__all__ = [
    "moda_augment",
    "moda_augment_multi",
]
