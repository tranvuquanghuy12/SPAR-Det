#!/usr/bin/env python
# coding: utf-8
import warnings
warnings.filterwarnings(action='ignore')

from torch.utils.tensorboard import SummaryWriter

import random
import numpy as np
import os
import math  # >>> added
from pathlib import Path  # >>> added
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from torchvision import transforms
import segmentation_models_pytorch as smp

from dataloader.dior import dior
# from utils.custom_utils import calculate_dice_iou  # 이미 있다면 이걸 써도 됩니다. 여기서는 내부 구현을 제공합니다.

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

writer = SummaryWriter("Segmentation")
CFG = {
    'NUM_CLASS':21,
    'IMG_SIZE':800,
    'EPOCHS':200,
    'LR':3e-4,
    'BATCH_SIZE':4,
    'SEED':41,
    'CLASS_SEGMENTATION':True,
    'CH4':True
}

if CFG['CH4'] :
    image_mean=[0.485, 0.456, 0.406, 0]
    image_std=[0.229, 0.224, 0.225, 1]
else :
    image_mean=[0.485, 0.456, 0.406]
    image_std=[0.229, 0.224, 0.225]

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

seed_everything(CFG['SEED']) # Seed 고정

transform = transforms.Compose([
    transforms.Resize((800, 800)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


from torch.utils.data import DataLoader

json_dir = "/home/user/Music/DIOR/annotations/"
image_dir = "/home/user/Music/DIOR/images/"
save_dir = "/home/user/Music/segmentation/save/"
Path(save_dir).mkdir(parents=True, exist_ok=True)  # >>> added

train_dataset = dior(image_dir=image_dir, json_dir=json_dir, image_set='trainval', transform=transform)
train_dataloader = DataLoader(train_dataset, batch_size=CFG['BATCH_SIZE'], shuffle=True, num_workers=4)

test_dataset = dior(image_dir=image_dir, json_dir=json_dir, image_set='test',  transform=transform)
test_dataloader = DataLoader(test_dataset, batch_size=CFG['BATCH_SIZE'], shuffle=False, num_workers=4)

criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
segmentation_class = 21  # background(0) + 8 classes 라는 가정

model = smp.UnetPlusPlus(
    encoder_name="resnet50",
    encoder_weights="imagenet",
    in_channels=3,
    classes=segmentation_class,
)
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=CFG['LR'])

from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()  # AMP용 scaler

# >>> added: IoU / Dice 계산 함수 (multi-class, ignore_index 지원)
def compute_iou_dice(pred, target, num_classes, ignore_index=0):
    """
    pred: [B, H, W] (argmax 결과)
    target: [B, H, W]
    return: mean_iou, mean_dice
    """
    ious, dices = [], []
    for cls in range(num_classes):
        if cls == ignore_index:
            continue
        pred_c = (pred == cls)
        target_c = (target == cls)

        inter = (pred_c & target_c).sum().item()
        pred_sum = pred_c.sum().item()
        target_sum = target_c.sum().item()
        union = pred_sum + target_sum - inter

        if target_sum == 0 and pred_sum == 0:
            # 데이터에 그 클래스가 전혀 없으면 스킵
            continue

        iou = inter / (union + 1e-7)
        dice = (2 * inter) / (pred_sum + target_sum + 1e-7)
        ious.append(iou)
        dices.append(dice)

    mean_iou = float(np.mean(ious)) if len(ious) > 0 else 0.0
    mean_dice = float(np.mean(dices)) if len(dices) > 0 else 0.0
    return mean_iou, mean_dice

# >>> added: 평가 함수
@torch.no_grad()
def evaluate(model, dataloader, num_classes, ignore_index=0, use_amp=True):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    iou_scores = []
    dice_scores = []

    for images in tqdm(dataloader, desc="Eval", leave=False):
        masks = [mask[3:, :, :].squeeze(0).to(device) for mask in images]  # list of [H, W]
        images = [img[:3, :, :].to(device) for img in images]
        masks = torch.stack(masks).long()
        images = torch.stack(images)

        with autocast(enabled=use_amp):
            outputs = model(images)  # [B, C, H, W]
            loss = criterion(outputs, masks)
            preds = torch.argmax(outputs, dim=1)

        mean_iou, mean_dice = compute_iou_dice(preds, masks, num_classes, ignore_index)
        iou_scores.append(mean_iou)
        dice_scores.append(mean_dice)

        total_loss += loss.item()
        num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    avg_iou = float(np.mean(iou_scores)) if len(iou_scores) > 0 else 0.0
    avg_dice = float(np.mean(dice_scores)) if len(dice_scores) > 0 else 0.0
    return avg_loss, avg_iou, avg_dice

# >>> added: 체크포인트 저장 함수
def save_checkpoint(epoch, model, optimizer, scaler, metrics, save_dir, is_best=False, tag=None):
    """
    metrics: dict like {"tr_loss":..., "val_loss":..., "val_iou":..., "val_dice":...}
    tag: 문자열이 들어오면 파일명 뒤에 붙여줍니다 (e.g., every_10ep)
    """
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "metrics": metrics,
        "cfg": CFG,
    }
    suffix = f"_ep{epoch:03d}"
    if tag is not None:
        suffix += f"_{tag}"
    filename = os.path.join(save_dir, f"unet_resnet50{suffix}.pth")
    torch.save(ckpt, filename)

    # 마지막 모델 갱신
    last_path = os.path.join(save_dir, "last.pth")
    torch.save(ckpt, last_path)

    # 최고 성능 모델 갱신
    if is_best:
        best_path = os.path.join(save_dir, "best.pth")
        torch.save(ckpt, best_path)

best_val_iou = -1.0  # >>> added

for epoch in range(CFG["EPOCHS"]):
    model.train()
    epoch_loss = 0.0
    num_batches = 0

    for images in tqdm(train_dataloader, desc=f"Train {epoch}"):
        masks = [mask[3:, :, :].squeeze(0).to(device) for mask in images]  # list of [H, W]
        images = [img[:3, :, :].to(device) for img in images]

        masks = torch.stack(masks).long()
        images = torch.stack(images)

        optimizer.zero_grad()
        with autocast():  # FP16으로 forward + loss 계산
            outputs = model(images)  # [B, C, H, W]
            loss = criterion(outputs, masks)

        scaler.scale(loss).backward()      # scaled backward
        scaler.step(optimizer)             # optimizer step
        scaler.update()                    # scaler 갱신

        epoch_loss += loss.item()
        num_batches += 1

    tr_loss = epoch_loss / num_batches
    print(f"[Epoch {epoch}] Train Loss: {tr_loss:.4f}")
    writer.add_scalar("Loss/train", tr_loss, epoch)

    # ---------- Evaluation on test set ----------
    val_loss, val_iou, val_dice = evaluate(model,
                                           test_dataloader,
                                           num_classes=segmentation_class,
                                           ignore_index=0,
                                           use_amp=True)

    print(f"[Epoch {epoch}] Val Loss: {val_loss:.4f} | mIoU: {val_iou:.4f} | Dice: {val_dice:.4f}")
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Metric/val_mIoU", val_iou, epoch)
    writer.add_scalar("Metric/val_Dice", val_dice, epoch)

    # ---------- Save (best + every 10 epochs) ----------
    is_best = val_iou > best_val_iou
    if is_best:
        best_val_iou = val_iou

    metrics = {
        "tr_loss": tr_loss,
        "val_loss": val_loss,
        "val_iou": val_iou,
        "val_dice": val_dice,
        "best_val_iou": best_val_iou
    }

    # 10 epoch마다 저장 (epoch는 0부터 시작하니 epoch+1 사용)
    if (epoch + 1) % 10 == 0:
        save_checkpoint(epoch=epoch + 1,
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        metrics=metrics,
                        save_dir=save_dir,
                        is_best=is_best,
                        tag="every10ep")
    # best는 항상 갱신
    if is_best:
        save_checkpoint(epoch=epoch + 1,
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        metrics=metrics,
                        save_dir=save_dir,
                        is_best=True,
                        tag="best")

writer.close()
