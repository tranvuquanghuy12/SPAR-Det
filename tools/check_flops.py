import sys
import torch
from fvcore.nn import FlopCountAnalysis

sys.path.append('/home/user/mmdetection')

from mmdet.models.backbones import cahf
from mmdet.models.backbones import detectors_resnet
from mmdet.models.necks import fpn
from mmdet.models.necks import rfp

BACKBONE_MAP = {
    'cahf': cahf.CAHF_ResNet,
    'detectors_resnet': detectors_resnet.DetectoRS_ResNet,
}

NECK_MAP = {
    'fpn': fpn.FPN,
    'rfp': rfp.RFP,
}

def calc_backbone_flops(model_name, model_kwargs):
    ModelClass = BACKBONE_MAP[model_name]
    model = ModelClass(**model_kwargs).cuda()
    dummy_input = torch.randn(1, 3, 800, 800).cuda()
    model.eval()
    with torch.no_grad():
        output = model(dummy_input)
    if isinstance(output, torch.Tensor):
        output = [output]
    print(f"\n[{model_name}] Backbone FLOPs:")
    flops = FlopCountAnalysis(model, (dummy_input,))
    print(f"  Total: {flops.total() / 1e9:.3f} GFLOPs")
    print("  Output shapes:")
    for o in output:
        print(f"    {list(o.shape)}")
    return [o.cuda() for o in output]

def calc_neck_flops(model_name, input_shapes, model_kwargs):
    ModelClass = NECK_MAP[model_name]
    model = ModelClass(**model_kwargs).cuda()
    dummy_feats = [torch.randn(1, c, h, w).cuda() for (c, h, w) in input_shapes]
    model.eval()
    with torch.no_grad():
        output = model(tuple(dummy_feats))
    print(f"\n[{model_name}] Neck FLOPs:")
    flops = FlopCountAnalysis(model, (tuple(dummy_feats),))
    print(f"  Total: {flops.total() / 1e9:.3f} GFLOPs")
    return output

if __name__ == "__main__":
    cahf_output = calc_backbone_flops('cahf', {
        'depth': 50,
        'output_img': False
    })
    cahf_shapes = [(f.shape[1], f.shape[2], f.shape[3]) for f in cahf_output]
    calc_neck_flops('fpn', cahf_shapes, {
        'in_channels': [256, 512, 1024, 2048],
        'out_channels': 256,
        'num_outs': 5
    })

    detectors_output = calc_backbone_flops('detectors_resnet', {
        'depth': 50,
        'output_img': False,
        'num_stages': 4,
        'out_indices': (0, 1, 2, 3),
        'frozen_stages': 1,
        'norm_cfg': dict(type='BN', requires_grad=True),
        'norm_eval': True,
        'conv_cfg': dict(type='ConvAWS'),
        'sac': dict(type='SAC', use_deform=True),
        'stage_with_sac': (False, True, True, True),
        'pretrained': 'torchvision://resnet50',
        'style': 'pytorch'
    })
    detectors_shapes = [(f.shape[1], f.shape[2], f.shape[3]) for f in detectors_output]
    calc_neck_flops('rfp', [(3, 800, 800)] + detectors_shapes, {
        'in_channels': [256, 512, 1024, 2048],
        'out_channels': 256,
        'num_outs': 5,
        'rfp_steps': 2,
        'aspp_out_channels': 64,
        'aspp_dilations': (1, 3, 6, 1),
        'rfp_backbone': dict(
            type='DetectoRS_ResNet',
            rfp_inplanes=256,
            depth=50,
            num_stages=4,
            out_indices=(0, 1, 2, 3),
            frozen_stages=1,
            norm_cfg=dict(type='BN', requires_grad=True),
            norm_eval=True,
            conv_cfg=dict(type='ConvAWS'),
            sac=dict(type='SAC', use_deform=True),
            stage_with_sac=(False, True, True, True),
            pretrained='torchvision://resnet50',
            style='pytorch'
        )
    })
