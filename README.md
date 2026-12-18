# MODA

This repo is an implementation for reproducing the paper *"Moda: Motion-drift augmentation for inertial human motion analysis"* (CVPR 2025).

## Overview

We propose **Motion-Drift Augmentation (MODA)**, an IMU-specific data augmentation technique that simulates the *drift* of body-worn IMUs during human motion. MODA exhibits superiority and versatility in five major deep learning settings across two IMU-based human motion analysis tasks, including Human Pose Estimation (HPE) and Human Action Recognition (HAR).

![MODA Overview](fig/teaser.png)

## Usage

Install the package (editable) and its dependencies:

```bash
pip install -e .
```

Run the MODA demo on a synthetic IMU signal:

```bash
python -m moda.cli --T 60 --versions 16
```

Package layout:

```
moda/
├── core/      # MODA (Eq.3-8); 5 baselines pending next batch
├── utils/     # SO(3) math, IMU signal model (Eq.1-2)
├── pipeline/  # MODA augmentation scheduler
├── config/    # hyper-parameters (methods.yaml, appendix-style, 4 versions/method)
└── data/      # data loaders (interface reserved for external data)
```

## Example

Inputs and outputs of the IMU signal model:

- Input: `R_bone` `(T, 3, 3)`, `a_bone` `(T, 3)`, `P_GM` `(3, 3)`
- Output: `R_sensor` `(T, 3, 3)`, `a_sensor` `(T, 3)`

```python
import torch
from moda.utils.imu_signal import generate_raw_readings

T = 50
R_bone = torch.eye(3).expand(T, 3, 3).clone()  # replace with real rotation matrices
a_bone = torch.randn(T, 3) * 0.1  # replace with real acceleration measurements
P_GM = torch.eye(3)  # replace with the real calibration matrix

signal = generate_raw_readings(R_bone, a_bone, P_GM)
R_sensor, a_sensor = signal.R_sensor, signal.a_sensor

print(R_sensor.shape, a_sensor.shape)  # torch.Size([50, 3, 3]) torch.Size([50, 3])
```

## Dataset

The main training dataset is [AMASS](https://amass.is.tue.mpg.de/), which can be downloaded from the official website.

For the detailed data preprocessing pipeline, please refer to the code in [RE_ASIP](https://github.com/zxwyh2001/RE_ASIP).


## Citation

If you find the project helpful, please consider citing us:

```bibtex
@inproceedings{wu2025moda,
  title={Moda: Motion-drift augmentation for inertial human motion analysis},
  author={Wu, Yinghao and Guo, Shihui and Qin, Yipeng},
  booktitle={2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={27771--27781},
  year={2025},
  organization={IEEE}
}
```
