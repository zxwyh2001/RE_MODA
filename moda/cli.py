"""Command-line entry point for reproducing MODA and the 5 baseline augmentations.

Examples:
    python -m moda.cli --T 200 --versions 4
"""

import argparse

import torch

from .utils.imu_signal import IMUSignal, generate_raw_readings
from .utils.so3_utils import is_orthogonal
from .pipeline.augment import augment_imu
from .data.loaders import load_synthetic
from .config import CFG


def main():
    parser = argparse.ArgumentParser(description="MODA reproduction demo")
    parser.add_argument("--T", type=int, default=200, help="sequence length")
    parser.add_argument("--versions", type=int, default=None,
                        help="number of augmented versions per method "
                             "(default: config/methods.yaml 'versions')")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    R_bone, a_bone, P_GM = load_synthetic(args.T)

    # 1. generate *original* readings (Eq.1, Eq.2)
    original = generate_raw_readings(R_bone, a_bone, P_GM)
    print(f"[original] R {tuple(original.R_sensor.shape)} "
          f"a {tuple(original.a_sensor.shape)}")

    # attach bone motion so MODA can augment from the source
    original.R_bone = R_bone
    original.a_bone = a_bone
    original.P_GM = P_GM

    # 2. run MODA augmentation (this batch)
    results = augment_imu(original, versions=args.versions)
    moda_sigs = results["moda"]
    print(f"\nMODA generated {len(moda_sigs)} augmented versions.")

    # 3. quick sanity check on MODA orthogonality (stays on SO(3))
    ortho_ok = all(is_orthogonal(s.R_sensor) for s in moda_sigs)
    print(f"MODA rotation matrices stay on SO(3): {ortho_ok}")

    return results


if __name__ == "__main__":
    main()
