"""MODA: Motion-Drift Augmentation (Paper Eq.3 - Eq.8).

The augmentation simulates the *drift* of body-worn IMUs by perturbing the
unknown offset terms with (i) a self-rotating global-frame rotation offset and
(ii) a sliding meta-frame acceleration offset, then re-generating the readings.

Self-rotation offset (Eq.r_g_offset):
    R^G_offset(t) = R^G_offset(t-1) \Delta\hat{R}(t)
    \Delta\hat{R}(t) = euler_to_SO3( \Delta\hat{\theta}(t) )
    \Delta\hat{\theta}(t) ~ N(\u03bc, \u03c3^2)            (XYZ / aerospace)

Sliding offset (Eq.a_m_offset / d--a):
    a^M_offset(t) = a^M_offset(t-1) + \Delta\hat{a}(t)
    \Delta\hat{a}(t) = \Delta\hat{v}(t+1) - \Delta\hat{v}(t)
    \Delta\hat{v}(t) = \Delta\hat{d}(t+1) - \Delta\hat{d}(t)
    \Delta\hat{d}(t) ~ N(\u03bc, \u03c3^2)
"""

import torch

from ..utils.so3_utils import euler_to_SO3, project_SO3
from ..config import CFG


def _self_rotation_offset(T: int, mu: float, sigma: float, sequence: str,
                          device, dtype) -> torch.Tensor:
    """Build R^G_offset(t) for t=0..T-1 (Eq.r_g_offset).

    Returns (T, 3, 3) with R_offset(0) = I and cumulative product of small
    rotations drawn from N(mu, sigma^2) along each Euler axis.
    """
    dtheta = torch.randn(T, 3, device=device, dtype=dtype) * sigma + mu
    dR = euler_to_SO3(dtheta, sequence=sequence)  # (T,3,3)
    R_offset = torch.empty(T, 3, 3, device=device, dtype=dtype)
    R_offset[0] = torch.eye(3, device=device, dtype=dtype)
    for t in range(1, T):
        R_offset[t] = project_SO3(R_offset[t - 1] @ dR[t])
    return R_offset


def _sliding_acc_offset(T: int, mu: float, sigma: float,
                        device, dtype) -> torch.Tensor:
    """Build a^M_offset(t) for t=0..T-1 (Eq.a_m_offset, d--a).

    Random walk driven by second-order differences of a Gaussian displacement.
    """
    d = torch.randn(T, 3, device=device, dtype=dtype) * sigma + mu  # displacement
    v = d[1:] - d[:-1]                                              # velocity diff
    a = v[1:] - v[:-1]                                             # accel diff (T-2)
    a_pad = torch.zeros(T, 3, device=device, dtype=dtype)
    a_pad[1:T - 1] = a
    offset = torch.cumsum(a_pad, dim=0)                            # sliding accumulation
    return offset


def moda_augment(R_bone: torch.Tensor, a_bone: torch.Tensor, P_GM: torch.Tensor,
                 cfg: dict = None, seed: int = None) -> "IMUSignal":
    """Apply MODA to one IMU's bone motion and return augmented readings.

        \hat{R}^G_sensor(t) = P^{GM} R^M_bone(t) (R^G_offset(t))^{-1}
        \hat{a}^S_sensor(t)  = (\hat{R}^G_sensor(t))^{-1} (P^{GM})^{-1}
                               (a^M_bone(t) + a^M_offset(t))

    Args:
        cfg: dict of MODA hyper-parameters (defaults to config.CFG["moda"]).
    """
    if cfg is None:
        cfg = CFG["moda"]
    if seed is not None:
        torch.manual_seed(seed)
    T = R_bone.shape[0]
    device, dtype = R_bone.device, R_bone.dtype

    # sigma is taken in absolute value: the appendix uses a negative sigma for
    # versions 2 & 3 to flip the drift direction, which is purely a sign choice.
    mu_rot = cfg["mu_rot"]
    sigma_rot = abs(cfg["sigma_rot"])
    mu_acc = cfg["mu_acc"]
    sigma_acc = abs(cfg["sigma_acc"])
    seq = cfg.get("euler_sequence", "XYZ")

    R_offset = _self_rotation_offset(T, mu_rot, sigma_rot, seq, device, dtype)
    a_offset = _sliding_acc_offset(T, mu_acc, sigma_acc, device, dtype)

    R_hat = P_GM @ R_bone @ R_offset.transpose(-1, -2)
    R_hat_inv = R_hat.transpose(-1, -2)
    P_inv = torch.linalg.inv(P_GM)
    a_hat = (R_hat_inv @ P_inv @ (a_bone + a_offset).unsqueeze(-1)).squeeze(-1)

    from ..utils.imu_signal import IMUSignal
    return IMUSignal(R_sensor=R_hat, a_sensor=a_hat)


def moda_augment_multi(R_bone, a_bone, P_GM, versions: int = 4, cfg: dict = None,
                       seed_base: int = 0):
    """Return a list of `versions` MODA-augmented IMUSignal objects."""
    if cfg is None:
        cfg = CFG["moda"]
    out = []
    for i in range(versions):
        ver_cfg = {k: (v[i % len(v)] if isinstance(v, (list, tuple)) else v)
                   for k, v in cfg.items()}
        out.append(moda_augment(R_bone, a_bone, P_GM, cfg=ver_cfg,
                                 seed=seed_base + i * 1000))
    return out


if __name__ == "__main__":
    T = 100
    R_bone = torch.eye(3).expand(T, 3, 3).clone()
    a_bone = torch.randn(T, 3) * 0.1
    P_GM = torch.eye(3)
    sig = moda_augment(R_bone, a_bone, P_GM, seed=0)
    print("MODA R:", sig.R_sensor.shape, "a:", sig.a_sensor.shape)
