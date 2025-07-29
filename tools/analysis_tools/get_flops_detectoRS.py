import argparse
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from mmengine.config import Config, DictAction
from mmengine.logging import MMLogger
from mmengine.model import revert_sync_batchnorm
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmengine.utils import digit_version
from mmdet.registry import MODELS

try:
    from mmengine.analysis import get_model_complexity_info
    from mmengine.analysis.print_helper import _format_size
except ImportError:
    raise ImportError('Please upgrade mmengine >= 0.6.0')

# Backbone + Neck + RPN 모델만 계산
class BackboneNeckRPNOnly(nn.Module):
    def __init__(self, detector_model):
        super().__init__()
        self.backbone = detector_model.backbone
        self.neck = detector_model.neck
        self.rpn_head = detector_model.rpn_head

    def forward(self, x):
        if hasattr(self.backbone, 'forward_single'):
            feats = self.backbone.forward_single(x)
            feats = [feats]  # 리스트로 감싸서 neck에 전달
        else:
            feats = self.backbone(x)
        feats = self.neck(feats)
        outs = self.rpn_head(feats)
        return outs

def parse_args():
    parser = argparse.ArgumentParser(description='Get a detector flops (Backbone+Neck+RPN only)')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--num-images', type=int, default=100, help='num images of calculate model flops')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction, help='override some settings in config')
    return parser.parse_args()

def inference(args, logger):
    if digit_version(torch.__version__) < digit_version('1.12'):
        logger.warning('Torch version < 1.12 may have tracing issues.')

    cfg = Config.fromfile(args.config)
    cfg.val_dataloader.batch_size = 1
    cfg.work_dir = tempfile.TemporaryDirectory().name
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    init_default_scope(cfg.get('default_scope', 'mmdet'))

    result = {}
    avg_flops = []
    data_loader = Runner.build_dataloader(cfg.val_dataloader)
    model_full = MODELS.build(cfg.model)
    model = BackboneNeckRPNOnly(model_full).cuda() if torch.cuda.is_available() else BackboneNeckRPNOnly(model_full)
    model = revert_sync_batchnorm(model)
    model.eval()

    for idx, data_batch in enumerate(data_loader):
        if idx == args.num_images:
            break
        inputs = data_batch['inputs']
        meta = data_batch['data_samples'][0].metainfo
        result['ori_shape'] = meta.get('ori_shape', None)
        result['pad_shape'] = meta.get('pad_shape', None)
        
        outputs = get_model_complexity_info(
            model, None, inputs=inputs, show_table=False, show_arch=False)
        
        avg_flops.append(outputs['flops'])
        params = outputs['params']
        result['compute_type'] = 'Backbone+Neck+RPN only'
    del data_loader

    result['flops'] = _format_size(int(np.average(avg_flops)))
    result['params'] = _format_size(params)
    return result

def main():
    args = parse_args()
    logger = MMLogger.get_instance(name='MMLogger')
    result = inference(args, logger)
    split_line = '=' * 30
    ori_shape = result['ori_shape']
    pad_shape = result['pad_shape']
    flops = result['flops']
    params = result['params']
    compute_type = result['compute_type']

    if pad_shape != ori_shape:
        print(f'{split_line}\nUse size divisor set input shape from {ori_shape} to {pad_shape}')
    print(f'{split_line}\nCompute type: {compute_type}\nInput shape: {pad_shape}\nFLOPs: {flops}\nParams: {params}\n{split_line}')
    print('!!! FLOPs 계산 결과는 Backbone+Neck+RPN까지만 포함됩니다. RoI Head는 제외됨.')

if __name__ == '__main__':
    main()
