"""Unified augmentation scheduler for MODA + 5 baselines.

Each method generates `versions` augmented copies (default 4, from config).
All hyper-parameters are read from config/methods.yaml.
"""

from typing import Dict, List

import torch

from ..utils.imu_signal import IMUSignal
from .. import core, config


def augment_imu(signal: IMUSignal, versions: int = None) -> Dict[str, List[IMUSignal]]:
    """Return a dict mapping method name -> list of augmented IMUSignals.

    This batch publishes the MODA branch. The 5 baseline augmentations are
    implemented in moda/core/baselines.py but are not yet wired into this
    scheduler (imported lazily only if available).

    Args:
        versions: number of augmented copies per method. Defaults to
            config value CFG["versions"].
    """
    if versions is None:
        versions = config.CFG.get("versions", 4)

    out: Dict[str, List[IMUSignal]] = {}

    # MODA needs P_GM and the bone motion; fall back to sensor-frame if absent.
    P_GM = getattr(signal, "P_GM", torch.eye(3))
    R_bone = getattr(signal, "R_bone", None)
    a_bone = getattr(signal, "a_bone", None)

    if R_bone is not None and a_bone is not None:
        out["moda"] = core.moda.moda_augment_multi(
            R_bone, a_bone, P_GM, versions=versions, cfg=config.CFG["moda"])
    else:
        out["moda"] = []
        moda_cfg = config.CFG["moda"]
        for i in range(versions):
            ver_cfg = {k: (v[i % len(v)] if isinstance(v, (list, tuple)) else v)
                       for k, v in moda_cfg.items()}
            out["moda"].append(
                core.moda.moda_augment(signal.R_sensor, signal.a_sensor, P_GM,
                                       cfg=ver_cfg, seed=i * 1000))

    # Baselines are wired in a later batch; import lazily so this module works
    # even if moda.core.baselines is not yet published.
    try:
        from ..core import baselines  # noqa: F401
        base = baselines.run_all_baselines(signal, versions=versions)
        out.update(base)
    except ImportError:
        pass

    return out


if __name__ == "__main__":
    T = 120
    sig = IMUSignal(R_sensor=torch.eye(3).expand(T, 3, 3).clone(),
                    a_sensor=torch.randn(T, 3) * 0.1)
    res = augment_imu(sig)
    for k, v in res.items():
        print(f"{k:14s}: {len(v)} versions")
