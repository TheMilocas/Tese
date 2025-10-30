#!/usr/bin/env python3
"""
Evaluation script for PVA results only.
- Loads original and generated images from folders
- Uses a single global mask image applied to all samples
- Matches inpainted_{number}.png ↔ originals/{number}.png
- Computes LPIPS, FID, and mFID with bootstrap
- Saves results CSVs and plots
"""

import os
import re
import glob
import tempfile
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
import torch
from torchvision import transforms
import seaborn as sns
import matplotlib.pyplot as plt

from cleanfid import fid
from cleanfid.features import build_feature_extractor
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

# ---------------- CONFIG ----------------
PVA_DIR = "PVA-CelebAHQ-IDI/results"       
ORIGINAL_DIR = "datasets/celebahq/test/images"  
MASK_PATH = "PVA-CelebAHQ-IDI/mask.png"    
NEW_CSV_PATH = "EVALUATION_OF_IMAGE_QUALITY_new/results_pva_clean.csv"
LPIPS_PER_IMAGE_CSV = "EVALUATION_OF_IMAGE_QUALITY_new/lpips_per_image_pva.csv"
BOOTSTRAP_ITERS = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(os.path.dirname(NEW_CSV_PATH), exist_ok=True)

# ---------------- TRANSFORMS / METRICS ----------------
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])
lpips_metric = LearnedPerceptualImagePatchSimilarity(normalize=True).to(DEVICE)
cf_model = build_feature_extractor(mode="clean", device=DEVICE)

# ---------------- HELPERS ----------------
def parse_sample_index(fname):
    """Extract numeric ID from filename like inpainted_42.png or 42.png"""
    m = re.search(r"0*([0-9]+)\.png$", fname, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None

def apply_binary_mask_pil(img_pil: Image.Image, mask_pil: Image.Image):
    """Apply a binary mask to an image (zero out masked areas)."""
    img = img_pil.convert("RGB").resize((256, 256))
    mask = mask_pil.convert("L").resize((256, 256))
    img_arr = np.array(img, dtype=np.uint8)
    mask_arr = (np.array(mask) > 127).astype(np.uint8)
    mask_3 = np.stack([mask_arr]*3, axis=-1)
    return Image.fromarray((img_arr * mask_3).astype(np.uint8))

def compute_features_for_paths(paths):
    if len(paths) == 0:
        return np.zeros((0, 0))
    feats = fid.get_files_features(paths, cf_model)
    return np.array(feats)

def frechet_distance_from_feats(a_feats, b_feats):
    mu_a, cov_a = np.mean(a_feats, axis=0), np.cov(a_feats, rowvar=False)
    mu_b, cov_b = np.mean(b_feats, axis=0), np.cov(b_feats, rowvar=False)
    return fid.frechet_distance(mu_a, cov_a, mu_b, cov_b)

def bootstrap_fid_from_feats(a_feats, b_feats, n_iter=200):
    n = a_feats.shape[0]
    if n == 0:
        return np.array([])
    boot = []
    for _ in range(n_iter):
        idxs = np.random.randint(0, n, size=n)
        try:
            val = frechet_distance_from_feats(a_feats[idxs], b_feats[idxs])
        except Exception:
            val = frechet_distance_from_feats(a_feats, b_feats)
        boot.append(val)
    return np.array(boot)

# ---------------- MAIN ----------------
method_name = "PVA"
method_dir = PVA_DIR

# Load single global mask once
if not os.path.exists(MASK_PATH):
    raise FileNotFoundError(f"Global mask file not found: {MASK_PATH}")
mask_global = Image.open(MASK_PATH).convert("L")

all_results = []
lpips_rows = []

with tempfile.TemporaryDirectory() as tmpdir:
    print(f"[INFO] Using temporary dir {tmpdir} for intermediate images")
    print(f"\n[INFO] Evaluating {method_name}")

    # Gather generated samples
    gen_paths_raw = sorted(glob.glob(os.path.join(method_dir, "*.png")))
    idx_to_gen = {}
    for p in gen_paths_raw:
        idx = parse_sample_index(os.path.basename(p))
        if idx is not None:
            idx_to_gen[idx] = p

    if len(idx_to_gen) == 0:
        raise RuntimeError(f"No matching generated images found in {method_dir}")

    matched_indices = sorted(idx_to_gen.keys())
    print(f"[INFO] Found {len(matched_indices)} matching generated samples")

    gen_tmp_paths, real_tmp_paths, mgen_tmp_paths, mreal_tmp_paths = [], [], [], []
    per_image_lpips = []

    for i, idx in enumerate(tqdm(matched_indices, desc=f"Preparing {method_name}")):
        gen_path = idx_to_gen[idx]
        orig_path = os.path.join(ORIGINAL_DIR, f"{idx}.png")

        if not os.path.exists(orig_path):
            print(f"[WARN] Missing original for index {idx}, skipping")
            continue

        gen_img = Image.open(gen_path).convert("RGB").resize((256, 256))
        orig = Image.open(orig_path).convert("RGB").resize((256, 256))

        # apply global mask
        masked_gen = apply_binary_mask_pil(gen_img, mask_global)
        masked_real = apply_binary_mask_pil(orig, mask_global)

        gen_tmp = os.path.join(tmpdir, f"{method_name}_gen_{i:06d}.png")
        real_tmp = os.path.join(tmpdir, f"{method_name}_real_{i:06d}.png")
        mgen_tmp = os.path.join(tmpdir, f"{method_name}_mgen_{i:06d}.png")
        mreal_tmp = os.path.join(tmpdir, f"{method_name}_mreal_{i:06d}.png")

        gen_img.save(gen_tmp)
        orig.save(real_tmp)
        masked_gen.save(mgen_tmp)
        masked_real.save(mreal_tmp)

        gen_tmp_paths.append(gen_tmp)
        real_tmp_paths.append(real_tmp)
        mgen_tmp_paths.append(mgen_tmp)
        mreal_tmp_paths.append(mreal_tmp)

        # LPIPS per-image
        g_t = transform(gen_img).unsqueeze(0).to(DEVICE)
        o_t = transform(orig).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            score = lpips_metric(g_t, o_t).item()
        per_image_lpips.append(score)
        lpips_rows.append({"method": method_name, "index": idx, "lpips": score})

    # --- Compute FID and mFID ---
    print("[INFO] Extracting features for FID computations...")
    gen_feats = compute_features_for_paths(gen_tmp_paths)
    real_feats = compute_features_for_paths(real_tmp_paths)
    mgen_feats = compute_features_for_paths(mgen_tmp_paths)
    mreal_feats = compute_features_for_paths(mreal_tmp_paths)

    print(f"[INFO] Bootstrapping FID/mFID distributions ({BOOTSTRAP_ITERS} iters)...")
    fid_boot = bootstrap_fid_from_feats(gen_feats, real_feats, n_iter=BOOTSTRAP_ITERS)
    mfid_boot = bootstrap_fid_from_feats(mgen_feats, mreal_feats, n_iter=BOOTSTRAP_ITERS)

    fid_mean, fid_std = (float(np.mean(fid_boot)), float(np.std(fid_boot))) if fid_boot.size else (np.nan, np.nan)
    mfid_mean, mfid_std = (float(np.mean(mfid_boot)), float(np.std(mfid_boot))) if mfid_boot.size else (np.nan, np.nan)
    lpips_mean = float(np.mean(per_image_lpips)) if per_image_lpips else float("nan")
    lpips_std = float(np.std(per_image_lpips)) if per_image_lpips else float("nan")

    all_results.append({
        "method": method_name,
        "n_samples": len(per_image_lpips),
        "FID_mean": fid_mean,
        "FID_std": fid_std,
        "mFID_mean": mfid_mean,
        "mFID_std": mfid_std,
        "LPIPS_mean": lpips_mean,
        "LPIPS_std": lpips_std
    })

# ---------------- SAVE RESULTS ----------------
results_df = pd.DataFrame(all_results)
results_df.to_csv(NEW_CSV_PATH, index=False)
print(f"\n[INFO] Saved summary results CSV to {NEW_CSV_PATH}")

lpips_df = pd.DataFrame(lpips_rows)
lpips_df.to_csv(LPIPS_PER_IMAGE_CSV, index=False)
print(f"[INFO] Saved per-image LPIPS to {LPIPS_PER_IMAGE_CSV}")

print("\nSUMMARY:")
print(results_df.to_string(index=False))
