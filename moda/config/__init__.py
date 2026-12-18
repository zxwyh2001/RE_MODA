"""Configuration loading for MODA reproduction.

Provides:
  load_config(path=None) -> dict   (nested dict from methods.yaml)
  CFG                          (default config, loaded at import)
"""

from .loader import load_config

CFG = load_config()
