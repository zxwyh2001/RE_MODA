"""IMU signal model and raw reading generation (Paper Eq.1, Eq.2).

Notation (paper):
  R^G_sensor(t)      : IMU rotation reading in global frame (SO(3))
  a^S_sensor(t)       : IMU acceleration reading in sensor frame (R^3)
  P^{GM}              : global->meta (device mount) transform (constant)
  R^M_bone(t)         : bone rotation in meta frame (input motion)
  R^G_offset(t)       : unknown global-frame mount offset (drift) (SO(3))
  a^M_bone(t)         : bone acceleration in meta frame (input motion)
  a^M_offset(t)       : unknown meta-frame acceleration offset (drift) (R^3)

Input convention (external): caller provides the *true* bone motion
  R^M_bone(t)  and  a^M_bone(t)  plus optional true offsets.
"""

from dataclasses import dataclass
from typing import Optional

import torch

from .so3_utils import project_SO3  # noqa: F401  (kept for API completeness)


@dataclass
class IMUSignal:
    """A single IMU's raw readings over T timesteps.

    R_sensor: (T, 3, 3) rotation matrices in global frame
    a_sensor: (T, 3)     accelerations in sensor frame
    """
    R_sensor: torch.Tensor
    a_sensor: torch.Tensor

    def __post_init__(self):
        assert self.R_sensor.dim() == 3 and self.R_sensor.shape[-2:] == (3, 3)
        assert self.a_sensor.dim() == 2 and self.a_sensor.shape[-1] == 3
        assert self.R_sensor.shape[0] == self.a_sensor.shape[0], \
            "R and a must share the same number of timesteps"


def generate_raw_readings(
    R_bone: torch.Tensor,
    a_bone: torch.Tensor,
    P_GM: torch.Tensor,
    R_offset: Optional[torch.Tensor] = None,
    a_offset: Optional[torch.Tensor] = None,
) -> IMUSignal:
    """Generate IMU raw readings from bone motion (Eq.1, Eq.2).

    Eq.1  R^G_sensor = P^{GM} R^M_bone (R^G_offset)^{-1}
    Eq.2  a^S_sensor = (R^G_sensor)^{-1} (P^{GM})^{-1} (a^M_bone + a^M_offset)

    Args:
        R_bone:  (T, 3, 3) bone rotation in meta frame
        a_bone:  (T, 3)    bone acceleration in meta frame
        P_GM:    (3, 3)    global->meta transform (constant)
        R_offset: optional (T, 3, 3) true global offset (defaults to identity)
        a_offset: optional (T, 3)    true acc offset (defaults to zero)
    """
    T = R_bone.shape[0]
    device, dtype = R_bone.device, R_bone.dtype
    if R_offset is None:
        R_offset = torch.eye(3, device=device, dtype=dtype).expand(T, 3, 3)
    if a_offset is None:
        a_offset = torch.zeros(T, 3, device=device, dtype=dtype)

    # Eq.1
    R_sensor = P_GM @ R_bone @ R_offset.transpose(-1, -2)
    # Eq.2
    R_sensor_inv = R_sensor.transpose(-1, -2)
    P_inv = torch.linalg.inv(P_GM)
    a_sensor = (R_sensor_inv @ P_inv @ (a_bone + a_offset).unsqueeze(-1)).squeeze(-1)
    return IMUSignal(R_sensor=R_sensor, a_sensor=a_sensor)


if __name__ == "__main__":
    T = 50
    R_bone = torch.eye(3).expand(T, 3, 3).clone()
    a_bone = torch.randn(T, 3) * 0.1
    P_GM = torch.eye(3)
    sig = generate_raw_readings(R_bone, a_bone, P_GM)
    print("R_sensor:", sig.R_sensor.shape, "a_sensor:", sig.a_sensor.shape)
