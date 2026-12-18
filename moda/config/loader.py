"""Load hyper-parameter configuration from methods.yaml.

Falls back to a built-in default dict if PyYAML is not installed or the file
is missing, so the code still runs without extra dependencies.
"""

import os

_DEFAULT = {
    "versions": 4,
    "moda": {
        "euler_sequence": "XYZ",
        "mu_rot":    [0.049087, -0.049087, 0.049087, -0.049087],
        "sigma_rot": [0.098175, 0.098175, -0.098175, -0.098175],
        "mu_acc":    [0.5, -0.5, 0.1, -0.1],
        "sigma_acc": [1.0, 1.0, 1.0, 1.0],
    },
    "jittering": {
        "mu_rot":    [0.0, 0.0, 0.0, 0.0],
        "mu_acc":    [0.5, -0.5, 0.1, -0.1],
        "sigma_rot": [1.0, 0.1, 0.5, 0.01],
        "sigma_acc": [1.0, 1.0, 1.0, 1.0],
    },
    "moving_average": {"kernel": [7, 15, 15, 31], "window": [15, 15, 31, 31]},
    "random_mask": {"mask_ratio": [0.1, 0.25, 0.5, 0.75]},
    "flipping": {"signs": [[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]]},
    "slicing": {"begin_frac": [0.0, 0.25, 0.5, 0.75], "end_frac": [0.25, 0.5, 0.75, 1.0]},
}

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_PATH = os.path.join(_HERE, "methods.yaml")


def load_config(path: str = None) -> dict:
    """Load config dict from a YAML file.

    If `path` is None, uses config/methods.yaml. If PyYAML is unavailable or
    the file does not exist, returns the built-in _DEFAULT.
    """
    path = path or _DEFAULT_PATH
    if not os.path.exists(path):
        return dict(_DEFAULT)
    try:
        import yaml
    except ImportError:
        return dict(_DEFAULT)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


if __name__ == "__main__":
    import json
    print(json.dumps(load_config(), indent=2))
