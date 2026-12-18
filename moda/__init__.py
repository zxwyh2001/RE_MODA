"""MODA (Motion-Drift Augmentation) reproduction package.

Public API (this batch):
  from moda import augment_imu, IMUSignal, generate_raw_readings
  from moda.core import moda_augment, moda_augment_multi
  from moda.utils import so3_utils, imu_signal

Typical usage:
  >>> from moda import augment_imu, IMUSignal
  >>> results = augment_imu(signal, versions=4)   # {'moda': [4 IMUSignals]}

Note: the 5 baseline augmentations (jittering / moving_average / random_mask /
flipping / slicing) are implemented in moda/core/baselines.py but are not yet
wired into the unified scheduler in this release; they will be open-sourced in
a subsequent batch.
"""

from .utils.imu_signal import IMUSignal, generate_raw_readings
from .pipeline.augment import augment_imu
from . import core, utils, pipeline, config

__all__ = [
    "IMUSignal",
    "generate_raw_readings",
    "augment_imu",
    "core",
    "utils",
    "pipeline",
    "config",
]
