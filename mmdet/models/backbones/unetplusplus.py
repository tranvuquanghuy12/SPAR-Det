import sys
import os
import torch
import torch.nn as nn
import torchvision
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch.nn.functional as F
from pathlib import Path
import torch
import segmentation_models_pytorch as smp

def Unetplusplus():
    model = smp.UnetPlusPlus(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        in_channels=3,
        classes=9,
    )

    # /home/user/Music/SPAR-Det-main/mmdet/models/backbones/unetplusplus.py
    # └─ (__file__).resolve().parents[4] == /home/user/Music
    ckpt_path = Path(__file__).resolve().parents[4] / 'pretrained' / '131.pth'

    # 존재 확인(디버깅에 도움)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    state = torch.load(str(ckpt_path), map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']  # 필요시 strict=False 고려

    model.load_state_dict(state)
    for param in model.parameters():
        param.requires_grad_(False)
    return model

