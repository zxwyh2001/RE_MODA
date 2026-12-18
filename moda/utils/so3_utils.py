"""Utility functions for SO(3) rotation matrices (PyTorch).

Implements the operations needed by the MODA paper:
  * euler_to_SO3 (Henderson 1977, XYZ / aerospace sequence)
  * random small rotation
  * nearest orthonormal (SVD) for numerical safety
"""

import torch


def euler_to_SO3(euler: torch.Tensor, sequence: str = "XYZ") -> torch.Tensor:
    """Convert Euler angles to a rotation matrix.

    Args:
        euler: tensor of shape (..., 3) with angles in radians.
        sequence: Euler convention. Default "XYZ" (aerospace, Henderson 1977).

    Returns:
        R: rotation matrix of shape (..., 3, 3).
    """
    x = euler[..., 0]
    y = euler[..., 1]
    z = euler[..., 2]

    cx, sx = torch.cos(x), torch.sin(x)
    cy, sy = torch.cos(y), torch.sin(y)
    cz, sz = torch.cos(z), torch.sin(z)

    Rx = torch.stack([
        torch.ones_like(x), torch.zeros_like(x), torch.zeros_like(x),
        torch.zeros_like(x), cx, -sx,
        torch.zeros_like(x), sx, cx,
    ], dim=-1).reshape(*x.shape, 3, 3)

    Ry = torch.stack([
        cy, torch.zeros_like(y), sy,
        torch.zeros_like(y), torch.ones_like(y), torch.zeros_like(y),
        -sy, torch.zeros_like(y), cy,
    ], dim=-1).reshape(*y.shape, 3, 3)

    Rz = torch.stack([
        cz, -sz, torch.zeros_like(z),
        sz, cz, torch.zeros_like(z),
        torch.zeros_like(z), torch.zeros_like(z), torch.ones_like(z),
    ], dim=-1).reshape(*z.shape, 3, 3)

    if sequence == "XYZ":
        R = Rz @ Ry @ Rx
    elif sequence == "ZYX":
        R = Rx @ Ry @ Rz
    else:
        raise ValueError(f"Unsupported Euler sequence: {sequence}")
    return R


def random_SO3(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Sample `n` random rotation matrices uniformly on SO(3)."""
    q = torch.randn(n, 4, device=device, dtype=dtype)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(n, 3, 3)
    return R


def project_SO3(R: torch.Tensor) -> torch.Tensor:
    """Project an approximate rotation matrix back onto SO(3) via SVD.

    Used only for numerical stability; MODA itself preserves orthogonality.
    """
    U, _, Vt = torch.linalg.svd(R)
    S = torch.eye(3, device=R.device, dtype=R.dtype).expand_as(U)
    S[..., 2, 2] = torch.linalg.det(U @ Vt)
    return U @ S @ Vt


def is_orthogonal(R: torch.Tensor, tol: float = 1e-4) -> bool:
    """Check whether R R^T ~ I (orthogonality property of SO(3))."""
    I = torch.eye(3, device=R.device, dtype=R.dtype)
    err = (R @ R.transpose(-1, -2) - I).abs().max().item()
    return err < tol


if __name__ == "__main__":
    e = torch.tensor([[0.1, -0.2, 0.05]])
    R = euler_to_SO3(e)
    print("R:", R.squeeze(0))
    print("orthogonal:", is_orthogonal(R))
    print("det:", torch.linalg.det(R).item())
