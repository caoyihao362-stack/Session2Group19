# -*- coding: utf-8 -*-

"""
usage example:
python MedSAM_Dice_Eval.py -i IDRiD_01.jpg -gt IDRiD_01_OD.tif -chk medsam_vit_b.pth --box "[2935, 1135, 3595, 1692]"
"""

# %% load environment
import numpy as np
import matplotlib.pyplot as plt
import os

join = os.path.join
import torch
from segment_anything import sam_model_registry
from skimage import io, transform
import cv2  # 增加 cv2 用于读取 Ground Truth
import torch.nn.functional as F
import argparse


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


# visualization functions
# source: https://github.com/facebookresearch/segment-anything/blob/main/notebooks/predictor_example.ipynb
def show_mask(mask, ax, random_color=False, custom_color=None):
    if custom_color is not None:
        color = custom_color
    elif random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        # 默认 MedSAM 的黄色
        color = np.array([251 / 255, 252 / 255, 30 / 255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(
        plt.Rectangle((x0, y0), w, h, edgecolor="blue", facecolor=(0, 0, 0, 0), lw=2)
    )


@torch.no_grad()
def medsam_inference(medsam_model, img_embed, box_1024, H, W):
    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)

    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    low_res_logits, _ = medsam_model.mask_decoder(
        image_embeddings=img_embed,  # (B, 256, 64, 64)
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
        sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
        dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
        multimask_output=False,
    )

    low_res_pred = torch.sigmoid(low_res_logits)  # (1, 1, 256, 256)

    low_res_pred = F.interpolate(
        low_res_pred,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )  # (1, 1, gt.shape)
    low_res_pred = low_res_pred.squeeze().cpu().numpy()  # (256, 256)
    medsam_seg = (low_res_pred > 0.5).astype(np.uint8)
    return medsam_seg


# %% load model and image
parser = argparse.ArgumentParser(
    description="run inference on testing set based on MedSAM and evaluate Dice"
)
parser.add_argument(
    "-i",
    "--data_path",
    type=str,
    required=True,
    help="path to the data folder or image",
)
parser.add_argument(
    "-gt",
    "--gt_path",
    type=str,
    required=True,
    help="path to the Ground Truth tif/png"
)
parser.add_argument(
    "-o",
    "--seg_path",
    type=str,
    default="assets/",
    help="path to the segmentation folder",
)
parser.add_argument(
    "--box",
    type=str,
    required=True,
    help="bounding box of the segmentation target, e.g. '[x_min, y_min, x_max, y_max]'",
)
parser.add_argument("--device", type=str, default="cuda:0", help="device")
parser.add_argument(
    "-chk",
    "--checkpoint",
    type=str,
    required=True,
    help="path to the trained model",
)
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

# %% image preprocessing
img_1024 = transform.resize(
    img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
).astype(np.uint8)
img_1024 = (img_1024 - img_1024.min()) / np.clip(
    img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None
)  # normalize to [0, 1], (H, W, 3)
# convert the shape to (3, H, W)
img_1024_tensor = (
    torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
)

box_np = np.array([[int(x) for x in args.box[1:-1].split(',')]])
# transfer box_np t0 1024x1024 scale
box_1024 = box_np / np.array([W, H, W, H]) * 1024

print("Calculating embedding and running inference...")
with torch.no_grad():
    image_embedding = medsam_model.image_encoder(img_1024_tensor)  # (1, 256, 64, 64)

medsam_seg = medsam_inference(medsam_model, image_embedding, box_1024, H, W)

# 自动创建输出文件夹，防止 FileNotFoundError
os.makedirs(args.seg_path, exist_ok=True)

# 保存时将 0/1 矩阵乘以 255，使其在普通看图软件中可见
io.imsave(
    join(args.seg_path, "seg_MedSAM_" + os.path.basename(args.data_path)),
    medsam_seg * 255,
    check_contrast=False,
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

# 颜色设置
gt_color = np.array([50 / 255, 205 / 255, 50 / 255, 0.6])  # 绿色代表 GT
medsam_color = np.array([251 / 255, 252 / 255, 30 / 255, 0.6])  # 黄色代表 MedSAM预测

# 图1：原图 + 框
axes[0].imshow(img_3c)
show_box(box_np[0], axes[0])
axes[0].set_title("Input Image & Box Prompt")
axes[0].axis('off')

# 图2：Ground Truth
axes[1].imshow(img_3c)
show_mask(gt_mask, axes[1], custom_color=gt_color)
axes[1].set_title("Ground Truth (Green)")
axes[1].axis('off')

# 图3：MedSAM 预测结果 + 真实 Dice
axes[2].imshow(img_3c)
show_mask(medsam_seg, axes[2], custom_color=medsam_color)
axes[2].set_title(f"MedSAM Prediction (Yellow)\nReal Dice: {real_dice:.4f}")
axes[2].axis('off')

plt.tight_layout()
plt.show()