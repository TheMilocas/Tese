import os
import numpy as np
import pandas as pd
from datasets import load_dataset
from torchvision import transforms
from PIL import Image
import seaborn as sns
import matplotlib.pyplot as plt
import torch

# ---------------- CONFIG ----------------
METRICS_CSV = "./DATASET_EVAL/CELEBAHQ/celebahq_clean_vs_masked_metrics.csv"
DATASET_NAME = "Milocas/celebahq_clean"
OUT_DIR = "./comparison_outputs_random_seed/mask_heatmaps_centroid"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(METRICS_CSV)
dataset = load_dataset(DATASET_NAME, split="train")

def mask_bin(area_frac):
    if area_frac <= 0.2:
        return "small"
    elif area_frac <= 0.4:
        return "medium"
    else:
        return "large"

df["mask_bin"] = df["relative_area"].apply(mask_bin)

transform_mask = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

def compute_centroid(mask_tensor):
    """Compute normalized centroid (x, y) of the mask"""
    y_idx, x_idx = torch.nonzero(mask_tensor, as_tuple=True)
    if len(x_idx) == 0:
        return None
    cx = torch.mean(x_idx.float()).item() / mask_tensor.shape[1]
    cy = torch.mean(y_idx.float()).item() / mask_tensor.shape[0]
    return cx, cy

# Collect centroids
centroids = {"small": [], "medium": [], "large": []}

for _, row in df.iterrows():
    idx = int(row["image_id"])
    mask_img = dataset[idx]["mask"].convert("L")
    mask_tensor = transform_mask(mask_img)[0] > 0.5
    c = compute_centroid(mask_tensor)
    if c:
        centroids[row["mask_bin"]].append(c)

# Plot 2D density heatmaps
for bin_name in ["small", "medium", "large"]:
    data = np.array(centroids[bin_name])
    if len(data) == 0:
        continue

    plt.figure(figsize=(6,5))
    sns.kdeplot(
        x=data[:,0], y=data[:,1],
        fill=True, cmap="magma", bw_adjust=0.2, levels=100, thresh=0.01
    )
    plt.gca().invert_yaxis()
    plt.title(f"Mask Centroid Density - {bin_name.capitalize()} Masks")
    plt.xlabel("X (normalized)")
    plt.ylabel("Y (normalized)")
    plt.savefig(os.path.join(OUT_DIR, f"centroid_heatmap_{bin_name}.png"), dpi=300, bbox_inches="tight")
