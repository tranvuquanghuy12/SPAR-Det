# Copyright (c) OpenMMLab. All rights reserved.
import copy
import warnings
from typing import List, Tuple, Union

import torch
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from .base import BaseDetector
from torchvision import transforms
from torch.nn import functional as F
import torch.nn as nn
from mmdet.models.backbones.unetplusplus import Unetplusplus

import cv2
import numpy as np

H, W = 800, 800  # Define the dimensions of the image

class ResidualBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None, apply_relu=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels, momentum=0.1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=0.1)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.apply_relu = apply_relu

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        if self.apply_relu:
            out = self.relu(out)
        return out


class BottleneckBlock(nn.Module):
    expansion = 2

    def __init__(self, in_channels, mid_channels, stride=1, downsample=None, apply_relu=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels, momentum=0.1)

        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels, momentum=0.1)

        self.conv3 = nn.Conv2d(mid_channels, mid_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(mid_channels * self.expansion, momentum=0.1)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.apply_relu = apply_relu

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        if self.apply_relu:
            out = self.relu(out)
        return out


class ChannelReducer(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, upsample_scale=None):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels, momentum=0.1)
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels, momentum=0.1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=True)
        self.upsample_scale = upsample_scale

    def forward(self, x):
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv1(x)
        x = self.bn2(x)
        x = self.relu(x)
        out = self.conv2(x)

        if self.upsample_scale is not None:
            out = F.interpolate(out, scale_factor=self.upsample_scale, mode='bilinear', align_corners=True)

        return out

def weighted_bce(bd_pre, target):
    n, c, h, w = bd_pre.size()
    log_p = bd_pre.permute(0,2,3,1).contiguous().view(1, -1)
    target_t = target.view(1, -1)

    pos_index = (target_t == 1)
    neg_index = (target_t == 0)

    weight = torch.zeros_like(log_p)
    pos_num = pos_index.sum()
    neg_num = neg_index.sum()
    sum_num = pos_num + neg_num
    weight[pos_index] = (neg_num * 1.0 / sum_num).half()
    weight[neg_index] = (pos_num * 1.0 / sum_num).half()

    loss = F.binary_cross_entropy_with_logits(log_p, target_t, weight, reduction='mean')

    return loss

class Geometric_loss(nn.Module):
    def __init__(self, coeff_bce = 1):
        super(Geometric_loss, self).__init__()
        self.coeff_bce = coeff_bce
        
    def forward(self, bd_pre, bd_gt):

        bce_loss = self.coeff_bce * weighted_bce(bd_pre, bd_gt)
        loss = bce_loss
        
        return loss
    


class Geometric_prior_loss(nn.Module):
    def __init__(self, *args, **kwargs):
        super(Geometric_prior_loss, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.reduce_network = ChannelReducer(256,256,1)

        self.g_loss = Geometric_loss() 
        
        self.threshold = torch.nn.Parameter(torch.tensor(0.35, 
                dtype=torch.float32, device=self.device).requires_grad_())

    
    def make_gt(self, gt_boxes):
        gaussian_imges = []
        for gt_box in gt_boxes:
            temp = self.draw_gaussian_on_image(gt_box.cuda())

            gaussian_imges.append(temp.unsqueeze(0))
            
        batch_tensor = torch.stack(gaussian_imges)  # Create a batch tensor
        return batch_tensor

        
    def draw_gaussian_on_image(self, boxes, sigma_scale=0.5, device='cuda'):
        """
        Draws Gaussian distributions on a single-channel (grayscale) image based on bounding boxes.

        Parameters:
        - boxes: List of bounding boxes, each defined as [x_min, y_min, x_max, y_max].
        - sigma_scale: Scaling factor for the Gaussian's standard deviation relative to the bounding box size.
        - device: Device to perform computations ('cuda' or 'cpu').

        Returns:
        - heatmap_np: Single-channel image containing the Gaussian heatmap as a NumPy array.
        """
        device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Initialize heatmap on the specified device
        heatmap = torch.zeros((H, W), dtype=torch.float32, device=device)

        # Create coordinate grids
        y_coords = torch.arange(H, device=device)
        x_coords = torch.arange(W, device=device)
        xv, yv = torch.meshgrid(x_coords, y_coords, indexing='xy')

        for box in boxes:
            # Convert box coordinates to float and move to device
            x_min, y_min, x_max, y_max = [float(coord) for coord in box]
            x_min, y_min, x_max, y_max = torch.tensor([x_min, y_min, x_max, y_max], device=device)

            # Calculate the center of the bounding box
            cx = (x_min + x_max) / 2
            cy = (y_min + y_max) / 2

            # Calculate the standard deviation for the Gaussian
            sigma = sigma_scale * ((x_max - x_min + y_max - y_min) / 2)

            # Compute the Gaussian distribution
            gaussian = torch.exp(-((xv - cx) ** 2 + (yv - cy) ** 2) / (2 * sigma ** 2))

            # Combine the current Gaussian with the heatmap
            heatmap = torch.maximum(heatmap, gaussian)

        # Ensure the heatmap is not empty before normalization
        if heatmap.numel() == 0 or torch.max(heatmap) == 0:
            raise ValueError("Heatmap is empty or contains only zeros. Check the input boxes and parameters.")

        # Normalize the heatmap to the range [0, 255]
        heatmap = heatmap / torch.max(heatmap) * 255.0

        # Move heatmap to CPU and convert to NumPy array

        return heatmap

    def forward(self, feature_obj, feature_seg, gt): 

        feature_seg = self.reduce_network(feature_seg)
        gaussian_image = self.make_gt(gt)
        del gt

        feature_seg = F.interpolate(feature_seg,gaussian_image.shape[2:] , mode='bilinear')
        target = feature_seg * 0.8 + gaussian_image* 0.2
        del gaussian_image , feature_seg

        target[target >  self.threshold ] = 1
        target[target <=  self.threshold ] = 0
        feature_obj = F.interpolate(
        feature_obj, target.shape[2:], mode='bilinear', align_corners=True)
        G_loss = self.g_loss(feature_obj, target)

        return G_loss
    
    
    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
                nowd_params += list(module.parameters())
        return nowd_params
    


@MODELS.register_module()
class TwoStageDetector(BaseDetector):
    """Base class for two-stage detectors.

    Two-stage detectors typically consisting of a region proposal network and a
    task-specific regression head.
    """

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 rpn_head: OptConfigType = None,
                 roi_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone = MODELS.build(backbone)

        if neck is not None:
            self.neck = MODELS.build(neck)

        if rpn_head is not None:
            rpn_train_cfg = train_cfg.rpn if train_cfg is not None else None
            rpn_head_ = rpn_head.copy()
            rpn_head_.update(train_cfg=rpn_train_cfg, test_cfg=test_cfg.rpn)
            rpn_head_num_classes = rpn_head_.get('num_classes', None)
            if rpn_head_num_classes is None:
                rpn_head_.update(num_classes=1)
            else:
                if rpn_head_num_classes != 1:
                    warnings.warn(
                        'The `num_classes` should be 1 in RPN, but get '
                        f'{rpn_head_num_classes}, please set '
                        'rpn_head.num_classes = 1 in your config file.')
                    rpn_head_.update(num_classes=1)
            self.rpn_head = MODELS.build(rpn_head_)

        if roi_head is not None:
            # update train and test cfg here for now
            # TODO: refactor assigner & sampler
            rcnn_train_cfg = train_cfg.rcnn if train_cfg is not None else None
            roi_head.update(train_cfg=rcnn_train_cfg)
            roi_head.update(test_cfg=test_cfg.rcnn)
            self.roi_head = MODELS.build(roi_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.reduce_network = ChannelReducer(256,256,1)
        self.geometric_loss_func = Geometric_prior_loss()
        self.unet_encoder = self.extract_layer(Unetplusplus().encoder)[0]
        self.unet_encoder.eval().cuda()
    def _load_from_state_dict(self, state_dict: dict, prefix: str,
                              local_metadata: dict, strict: bool,
                              missing_keys: Union[List[str], str],
                              unexpected_keys: Union[List[str], str],
                              error_msgs: Union[List[str], str]) -> None:
        """Exchange bbox_head key to rpn_head key when loading single-stage
        weights into two-stage model."""
        bbox_head_prefix = prefix + '.bbox_head' if prefix else 'bbox_head'
        bbox_head_keys = [
            k for k in state_dict.keys() if k.startswith(bbox_head_prefix)
        ]
        rpn_head_prefix = prefix + '.rpn_head' if prefix else 'rpn_head'
        rpn_head_keys = [
            k for k in state_dict.keys() if k.startswith(rpn_head_prefix)
        ]
        if len(bbox_head_keys) != 0 and len(rpn_head_keys) == 0:
            for bbox_head_key in bbox_head_keys:
                rpn_head_key = rpn_head_prefix + \
                               bbox_head_key[len(bbox_head_prefix):]
                state_dict[rpn_head_key] = state_dict.pop(bbox_head_key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata,
                                      strict, missing_keys, unexpected_keys,
                                      error_msgs)

    @property
    def with_rpn(self) -> bool:
        """bool: whether the detector has RPN"""
        return hasattr(self, 'rpn_head') and self.rpn_head is not None

    @property
    def with_roi_head(self) -> bool:
        """bool: whether the detector has a RoI head"""
        return hasattr(self, 'roi_head') and self.roi_head is not None

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        x = self.backbone(batch_inputs)
        if self.with_neck:
            x = self.neck(x)
        return x

    def _forward(self, batch_inputs: Tensor,
                 batch_data_samples: SampleList) -> tuple:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            tuple: A tuple of features from ``rpn_head`` and ``roi_head``
            forward.
        """
        results = ()
        x = self.extract_feat(batch_inputs)

        if self.with_rpn:
            rpn_results_list = self.rpn_head.predict(
                x, batch_data_samples, rescale=False)
        else:
            assert batch_data_samples[0].get('proposals', None) is not None
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]
        roi_outs = self.roi_head.forward(x, rpn_results_list,
                                         batch_data_samples)
        results = results + (roi_outs, )
        return results
    
    def preprocess_image(self, image_dict):

        image = cv2.imread(image_dict.get('img_path'))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        original_size = image.shape[:2] 
        pad_size_divisor=32
        
        image = cv2.resize(image, dsize=(W,H))
        # Flip the image horizontally if required
        if  image_dict.get('flip'):
            image = cv2.flip(image, 1)  # 1 indicates horizontal flipping

        # # Normalize the image
        image = image.astype(np.float32)
        image = (image - mean) / std

        # Convert to tensor
        image_tensor = torch.tensor(image).permute(2, 0, 1)  # Change to CxHxW

        # Padding
        _, height, width = image_tensor.shape
        pad_height = int(np.ceil(height / pad_size_divisor)) * pad_size_divisor
        pad_width = int(np.ceil(width / pad_size_divisor)) * pad_size_divisor

        padding = (0, 0, pad_width - width, pad_height - height)
        image_tensor = F.pad(image_tensor, padding)

        return image_tensor, original_size
        
    def prepare_batch(self, images_dict_list):
        images_tensor_list = []
        original_sizes = []

        for image_dict in images_dict_list:
            image_tensor, original_size = self.preprocess_image(image_dict)
            images_tensor_list.append(image_tensor)
            original_sizes.append(original_size)  # 원본 사이즈 저장

        batch_tensor = torch.stack(images_tensor_list)  # [B, C, H, W]
        return batch_tensor, original_sizes
    
    def prepare_gt(self, batch_data_samples, original_sizes, target_size=(H, W)):
        """
        Args:
            batch_data_samples (List[DetDataSample]): 각 샘플에 대한 GT 포함.
            original_sizes (List[Tuple[int, int]]): 각 이미지의 원본 크기 (H_orig, W_orig)
            target_size (Tuple[int, int]): 리사이즈된 이미지의 크기 (H_target, W_target)
        Returns:
            List[Tensor]: 스케일된 bounding box 리스트
        """
        gt_tensor_list = []

        H_target, W_target = target_size

        for gt_dict, (H_orig, W_orig) in zip(batch_data_samples, original_sizes):
            scale_x = W_target / W_orig
            scale_y = H_target / H_orig

            boxes = gt_dict.gt_instances.bboxes.clone().float()
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y

            gt_tensor_list.append(boxes)

        return gt_tensor_list
    
    def extract_layer(self, backbone) :
        bakcbone_children = list(backbone.children())

        layer1 = nn.Sequential(*bakcbone_children[:5])
        layer2 = bakcbone_children[5]
        layer3 = bakcbone_children[6]
        layer4 = bakcbone_children[7]

        return [layer1, layer2, layer3, layer4]
    @torch.no_grad()
    def return_segmentation_layer(self, input) -> Tensor:
        with torch.cuda.amp.autocast():
            return self.unet_encoder(input.float())  # inference on



    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (List[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components
        """
        x = self.extract_feat(batch_inputs)

        x_b0 = self.reduce_network(x[0])
        x_b1 = self.reduce_network(x[4])

        input_image, original_sizes = self.prepare_batch(batch_data_samples)
        image_gt = self.prepare_gt(batch_data_samples,original_sizes, (H,W))
        img = input_image.to(torch.float32).cuda()
        seg = self.return_segmentation_layer(img)
        
        losses = dict()

        
        Geometric_prior_loss = self.geometric_loss_func(x_b0, seg, image_gt) + self.geometric_loss_func(x_b1, seg, image_gt)

        losses["Geometric_prior_loss"] = Geometric_prior_loss.to("cuda")


        # RPN forward and loss
        if self.with_rpn:
            proposal_cfg = self.train_cfg.get('rpn_proposal',
                                              self.test_cfg.rpn)
            rpn_data_samples = copy.deepcopy(batch_data_samples)
            # set cat_id of gt_labels to 0 in RPN
            for data_sample in rpn_data_samples:
                data_sample.gt_instances.labels = \
                    torch.zeros_like(data_sample.gt_instances.labels)

            rpn_losses, rpn_results_list = self.rpn_head.loss_and_predict(
                x, rpn_data_samples, proposal_cfg=proposal_cfg)
            # avoid get same name with roi_head loss
            keys = rpn_losses.keys()
            for key in list(keys):
                if 'loss' in key and 'rpn' not in key:
                    rpn_losses[f'rpn_{key}'] = rpn_losses.pop(key)
            losses.update(rpn_losses)
        else:
            assert batch_data_samples[0].get('proposals', None) is not None
            # use pre-defined proposals in InstanceData for the second stage
            # to extract ROI features.
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]

        roi_losses = self.roi_head.loss(x, rpn_results_list,
                                        batch_data_samples)
        losses.update(roi_losses)

        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Return the detection results of the
            input images. The returns value is DetDataSample,
            which usually contain 'pred_instances'. And the
            ``pred_instances`` usually contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
                - masks (Tensor): Has a shape (num_instances, H, W).
        """

        assert self.with_bbox, 'Bbox head must be implemented.'
        x = self.extract_feat(batch_inputs)

        # If there are no pre-defined proposals, use RPN to get proposals
        if batch_data_samples[0].get('proposals', None) is None:
            rpn_results_list = self.rpn_head.predict(
                x, batch_data_samples, rescale=False)
        else:
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]

        results_list = self.roi_head.predict(
            x, rpn_results_list, batch_data_samples, rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples
