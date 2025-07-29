import os
import numpy as np
from tqdm import tqdm
import torch
import cv2

from mmengine.config import Config
from mmdet.apis import init_detector
from mmengine.dataset import Compose, default_collate

# 설정
config_file = '/home/user/Downloads/cascade-rcnn_cahf_v2_fpn_3x_rfla_loss_train_0.35_hcv2_8_2_new_gate.py'
checkpoint_file = '/home/user/Downloads/epoch_26.pth'
image_dir = '/home/user/data/aitod/images/test'
save_root = '/home/user/mmdetection/work_dirs/expert/x_raw_save/'
os.makedirs(save_root, exist_ok=True)

# 모델 초기화
cfg = Config.fromfile(config_file)
cfg.test_dataloader.dataset.pipeline[0] = dict(type='LoadImageFromNDArray')  # ensure image is loaded properly
model = init_detector(cfg, checkpoint_file, device='cuda:0')
model.eval()
test_pipeline = Compose(cfg.test_dataloader.dataset.pipeline)

# hook 함수: gate의 입력만 저장
def save_gate_input_hook(module, input, output):
    x = input[0].detach().cpu().numpy()  # [N, C]
    np.save(os.path.join(save_root, f"x_{save_gate_input_hook.idx:06}.npy"), x)
    save_gate_input_hook.idx += 1
save_gate_input_hook.idx = 0

# hook 등록
handle = model.roi_head.bbox_head[-1].gate.register_forward_hook(save_gate_input_hook)

# 이미지 추론 & x 저장
image_paths = sorted([f for f in os.listdir(image_dir) if f.endswith('.png')])
for path in tqdm(image_paths, desc="Extracting gate input"):
    img = cv2.cvtColor(cv2.imread(os.path.join(image_dir, path)), cv2.COLOR_BGR2RGB)
    data = dict(img=img.copy(), img_id=0)
    data = test_pipeline(data)
    batch_data = default_collate([data, data])  # batch size 2
    batch_data = model.data_preprocessor(batch_data, False)

    with torch.no_grad():
        _ = model.test_step(batch_data)

    torch.cuda.empty_cache()

handle.remove()
print("✅ x 저장 완료:", save_root)
