"""Data loaders for MODA.

The interface is reserved for external data: the user supplies the *bone*
motion (R_bone, a_bone) and the global->meta mount transform P_GM. Replace the
placeholder loader with a real one (e.g. reading the .pt files) as needed.
"""

import torch

from ..utils.so3_utils import euler_to_SO3


def load_synthetic(T: int = 200, device="cpu") -> tuple:
    """Placeholder data loader producing smooth synthetic bone motion.

    Returns (R_bone, a_bone, P_GM).
    """
    angles = torch.linspace(0, 1.5, T).unsqueeze(-1) * torch.randn(3)
    R_bone = euler_to_SO3(angles, sequence="XYZ").to(device)
    a_bone = torch.sin(torch.linspace(0, 6.28, T).unsqueeze(-1)) * 0.5
    a_bone = a_bone + torch.randn(T, 3) * 0.05
    a_bone = a_bone.to(device)
    P_GM = torch.eye(3, device=device)
    return R_bone, a_bone, P_GM


def load_from_pt(path: str, device="cpu") -> tuple:
    """Load bone motion from a .pt checkpoint.

    Expects a dict with keys 'R_bone', 'a_bone' (and optional 'P_GM').
    """
    data = torch.load(path, map_location=device)
    R_bone = data["R_bone"]
    a_bone = data["a_bone"]
    P_GM = data.get("P_GM", torch.eye(3, device=device))
    return R_bone, a_bone, P_GM
