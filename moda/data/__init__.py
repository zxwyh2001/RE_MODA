"""Data loading utilities.

The interface is reserved for external data: the user supplies the *bone*
motion (R_bone, a_bone) and the global->meta mount transform P_GM. Replace the
placeholder loader with a real one (e.g. reading the .pt files) as needed.
"""

from .loaders import load_synthetic, load_from_pt

__all__ = ["load_synthetic", "load_from_pt"]
