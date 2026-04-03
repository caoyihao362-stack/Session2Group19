# -*- coding: utf-8 -*-

"""
usage example:
# 多点输入并计算真实 Dice (终极版):
python 20260318.py -i IDRiD_01.jpg -gt IDRiD_01_OD.tif -chk medsam_vit_b.pth --point "[[3243, 1292], [3362, 1449]]"
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import ast
import cv2
import torch
import torch.nn.functional as F
import argparse

from segment_anything import sam_model_registry
from skimage import io, transform


# ==========================================
# 工具函数
# ==========================================
def calculate_dice(pred_mask, gt_mask):
    """计算真实的 Dice Score"""
    pred = np.asarray(pred_mask).astype(bool)
    gt = np.asarray(gt_mask).astype(bool)

    intersection = np.logical_and(pred, gt).sum()
    denominator = pred.sum() + gt.sum()

    if denominator == 0:
        return 1.0
    return 2.0 * intersection / denominator


def show_mask(mask, ax, custom_color=None):
    color = custom_color if custom_color is not None else np.array([251 / 255, 252 / 255, 30 / 255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_points(points, labels, ax):
    pos_points = points[labels == 1]
    neg_points = points[labels == 0]
    if len(pos_points) > 0:
        ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='o', s=100, edgecolor='white')
    if len(neg_points) > 0:
        ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='o', s=100, edgecolor='white')


# ==========================================
# 核心推理函数 (融合 MedSAM 预处理 + 最小面积策略)
# ==========================================
@torch.no_grad()
def medsam_inference(medsam_model, img_embed, point_1024, label, H, W):
    # 将点转换为 tensor
    point_coords = torch.as_tensor(point_1024, dtype=torch.float, device=img_embed.device)
    point_labels = torch.as_tensor(label, dtype=torch.int, device=img_embed.device)

    point_coords = point_coords[None, :, :]  # (1, N, 2)
    point_labels = point_labels[None, :]  # (1, N)

    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=(point_coords, point_labels),
        boxes=None,
        masks=None,
    )

    # 【修复1】：开启 multimask_output=True，让模型输出 3 个候选掩码
    low_res_logits, iou_predictions = medsam_model.mask_decoder(
        image_embeddings=img_embed,
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=True,
    )

    low_res_pred = torch.sigmoid(low_res_logits)

    # 还原到原始图片的真实 H, W，以便和真实的 Ground Truth 计算 Dice
    low_res_pred = F.interpolate(
        low_res_pred,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )
    low_res_pred = low_res_pred.squeeze().cpu().numpy()  # 形状变为 (3, H, W)
    masks_bool = (low_res_pred > 0.5).astype(np.uint8)

    # 【修复2】：致命问题修复！MedSAM 对点提示的置信度头已崩坏(会打出>1.0的分数)
    # 彻底放弃使用 np.argmax(scores)
    # 采用我们验证过的“最小面积策略 (Smallest Area Strategy)”
    areas = np.sum(masks_bool, axis=(1, 2))
    best_idx = np.argmin(areas)

    medsam_seg = masks_bool[best_idx]
    best_score = iou_predictions[0, best_idx].item()

    return medsam_seg, best_score


# %% 主程序
parser = argparse.ArgumentParser(description="run point inference on MedSAM and evaluate Real Dice")
parser.add_argument("-i", "--data_path", type=str, required=True, help="path to the data folder or image")
parser.add_argument("-gt", "--gt_path", type=str, required=True, help="path to the Ground Truth tif/png")
parser.add_argument("-o", "--seg_path", type=str, default="assets/", help="path to the segmentation folder")
parser.add_argument("--point", type=str, required=True, help="list of points for segmentation target")
parser.add_argument("--device", type=str, default="cuda:0", help="device")
parser.add_argument("-chk", "--checkpoint", type=str, required=True, help="path to the trained model")
args = parser.parse_args()

device = args.device
print("Loading MedSAM model...")
medsam_model = sam_model_registry["vit_b"](checkpoint=args.checkpoint)
medsam_model = medsam_model.to(device)
medsam_model.eval()

img_np = io.imread(args.data_path)
if len(img_np.shape) == 2:
    img_3c = np.repeat(img_np[:, :, None], 3, axis=-1)
else:
    img_3c = img_np
H, W, _ = img_3c.shape

# ==========================================
# 加载 Ground Truth
# ==========================================
gt_img = cv2.imread(args.gt_path, cv2.IMREAD_GRAYSCALE)
if gt_img is None:
    raise ValueError(f"无法读取 Ground Truth: {args.gt_path}")
gt_mask = (gt_img > 0).astype(np.uint8)

# 解析多个点坐标
try:
    point_list = ast.literal_eval(args.point)
    if isinstance(point_list[0], (int, float)):
        point_list = [point_list]
except Exception as e:
    raise ValueError(f"解析坐标失败，请确保格式正确，例如 '[[x1, y1], [x2, y2]]'。错误信息: {e}")

point_np = np.array(point_list)
label_np = np.ones(len(point_np), dtype=np.int32)

print("Calculating embedding and running inference...")

# ==========================================
# 【修复3】：使用 MedSAM 原生的预处理
# 暴力缩放至 1024x1024 + MinMax归一化 (迎合其训练分布，避免 Padding 黑边导致特征崩溃)
# ==========================================
img_1024 = transform.resize(
    img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
).astype(np.uint8)
img_1024 = (img_1024 - img_1024.min()) / np.clip(
    img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None
)
img_1024_tensor = torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)

# 坐标也必须按照相同的比例，暴力缩放映射到 1024 空间
point_1024 = point_np / np.array([W, H]) * 1024

with torch.no_grad():
    image_embedding = medsam_model.image_encoder(img_1024_tensor)

# 推理得到最优结果
medsam_seg, best_score = medsam_inference(medsam_model, image_embedding, point_1024, label_np, H, W)
print(f"-> Selected Mask Score (Hallucinated): {best_score:.4f}")

# 自动创建输出文件夹
os.makedirs(args.seg_path, exist_ok=True)
cv2.imwrite(
    os.path.join(args.seg_path, "seg_MedSAM_Point_" + os.path.basename(args.data_path)),
    medsam_seg * 255
)

# ==========================================
# 计算真实 Dice Score
# ==========================================
real_dice = calculate_dice(medsam_seg, gt_mask)
print("=" * 40)
print(f"✅ Real Dice Score calculated: {real_dice:.4f}")
print("=" * 40)

# %% visualize results
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

gt_color = np.array([50 / 255, 205 / 255, 50 / 255, 0.6])
medsam_color = np.array([251 / 255, 252 / 255, 30 / 255, 0.6])

axes[0].imshow(img_3c)
show_points(point_np, label_np, axes[0])
axes[0].set_title(f"Input Image & {len(point_np)} Point Prompts")
axes[0].axis('off')

axes[1].imshow(img_3c)
show_mask(gt_mask, axes[1], custom_color=gt_color)
axes[1].set_title("Ground Truth (Green)")
axes[1].axis('off')

axes[2].imshow(img_3c)
show_mask(medsam_seg, axes[2], custom_color=medsam_color)
show_points(point_np, label_np, axes[2])
axes[2].set_title(f"MedSAM Prediction (Yellow)\nReal Dice: {real_dice:.4f}")
axes[2].axis('off')

plt.tight_layout()
plt.show()