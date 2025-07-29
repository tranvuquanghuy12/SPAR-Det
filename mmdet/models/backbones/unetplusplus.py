import sys
import os
import torch
import torch.nn as nn
import torchvision
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch.nn.functional as F


import segmentation_models_pytorch as smp




def Unetplusplus():
    model = smp.UnetPlusPlus(
        encoder_name="resnet50",        # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
        encoder_weights="imagenet",     # use `imagenet` pre-trained weights for encoder initialization
        in_channels=3,                  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
        classes=9,                      # model output channels (number of classes in your dataset)
    )
    # model.load_state_dict(torch.load(cfg.unetplusplus))
    model.load_state_dict(torch.load("/home/user/끝난 연구/tiny_object_detection/model/pretrained/131.pth"))
    for param in model.parameters():
        param.requires_grad_(False)
    return model

