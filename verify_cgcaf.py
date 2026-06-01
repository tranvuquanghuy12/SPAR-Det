import sys
import os
import torch
from mmengine.config import Config
from mmdet.registry import MODELS

# Add current directory to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

try:
    print("1. Loading config...")
    cfg = Config.fromfile('configs/SPAR-Det/SPAR_Det_aitod_cgcaf.py')
    print("   Config loaded successfully!")
    
    print("2. Importing backbone file to trigger registry...")
    # Explicitly import to trigger registry decorator
    import mmdet.models.backbones.cgcaf as cgcaf
    
    print("   Checking registered backbones...")
    if 'CGCAF_ResNet' in MODELS:
        print("   CGCAF_ResNet is registered successfully in MODELS!")
    else:
        print("   ERROR: CGCAF_ResNet is NOT registered!")
        sys.exit(1)
        
    print("3. Building backbone model from config...")
    backbone_cfg = cfg.model.backbone
    print("   Backbone configuration:", backbone_cfg)
    backbone = MODELS.build(backbone_cfg)
    print("   Backbone built successfully!")
    
    print("4. Testing forward pass (if CUDA is available)...")
    if torch.cuda.is_available():
        backbone = backbone.cuda()
        backbone.eval()
        dummy_input = torch.randn(2, 3, 256, 256).cuda()
        with torch.no_grad():
            outputs = backbone(dummy_input)
        print("   Forward pass successful! Output shapes:")
        for idx, out in enumerate(outputs):
            print(f"     Output {idx}: {out.shape}")
    else:
        print("   CUDA not available, skipping forward pass test. Backbone creation was successful!")
        
    print("\nVerification Passed Successfully!")
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
