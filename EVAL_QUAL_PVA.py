#!/usr/bin/env python3
"""
FID/KID evaluation script for ControlNet vs PVA generated images on CelebAHQ.

- Generated images:
    - GEN_DIR_CN: ControlNet approach
    - GEN_DIR_PVA: PVA approach
    - Filenames: {ID}_{IMAGE_NUMBER}_{MASK_NUMBER}.jpg
- Ground truth images:
    - GT_DIR
    - Filenames: {ID}_{IMAGE_NUMBER}.jpg
- 3 masks per image
- Outputs summary CSV with FID/KID per method per mask
"""

import os
import glob
import re
import tempfile
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
import torch
from cleanfid import fid
from cleanfid.features import build_feature_extractor

# ---------------- CONFIG ----------------
GEN_DIR_CN = "ControlNet_plus_plus/train/COMPARE_PVA/output_base_new_common"
GEN_DIR_PVA = "PVA-CelebAHQ-IDI/results_fpip_small_1/Inpaint_Cross_common"
GT_DIR = "ControlNet_plus_plus/train/COMPARE_PVA/images"
OUT_DIR = "EVALUATION_OF_IMAGE_QUALITY"
RESULT_CSV = os.path.join(OUT_DIR, "fid_kid_results.csv")
TOTAL_MASKS = 3
BOOTSTRAP_ITERS = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- FEATURE EXTRACTOR ----------------
cf_model = build_feature_extractor(mode="clean", device=DEVICE)

# ---------------- HELPERS ----------------
def parse_gen_filename(fname):
    """
    Parses {ID}_{IMAGE_NUMBER}_{MASK_NUMBER}.jpg
    Returns (id, image_number, mask_number)
    """
    base = os.path.basename(fname)
    m = re.match(r"(\d+)_(\d+)_(\d+)\.jpg", base)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return None

def parse_gt_filename(fname):
    """
    Parses {ID}_{IMAGE_NUMBER}.jpg
    Returns (id, image_number)
    """
    base = os.path.basename(fname)
    m = re.match(r"(\d+)_(\d+)\.jpg", base)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None

def compute_features_for_paths(paths, model, batch_size=32):
    """Return numpy array (N, featdim) with features for image paths.
       Uses batch mode if available in your cleanfid version.
    """
    if len(paths) == 0:
        return np.zeros((0, 0))
    try:
        # Newer cleanfid versions (>=0.6.0)
        feats = fid.get_files_features(paths, model, batch_size=batch_size, use_tqdm=True)
    except TypeError:
        # Older versions: fallback without batching
        print("[WARN] cleanfid version does not support batch_size/use_tqdm; falling back to single-call.")
        feats = fid.get_files_features(paths, model)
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

def bootstrap_kid_from_feats(a_feats, b_feats, n_iter=200):
    n = a_feats.shape[0]
    if n == 0:
        return np.array([])
    boot = []
    for _ in range(n_iter):
        idxs = np.random.randint(0, n, size=n)
        val = fid.kernel_distance(a_feats[idxs], b_feats[idxs])
        boot.append(val*1000)  # scale to match CleanFID convention
    return np.array(boot)

# ---------------- LOAD FILES ----------------
# Ground truth images
gt_files = sorted(glob.glob(os.path.join(GT_DIR, "*.jpg")))
gt_dict = {}
for f in gt_files:
    parsed = parse_gt_filename(f)
    if parsed:
        id_, img_num = parsed
        gt_dict[(id_, img_num)] = f

# Methods and generated image directories
methods = {
    "ControlNet": GEN_DIR_CN,
    "PVA": GEN_DIR_PVA
}

all_results = []

# ---------------- MAIN LOOP ----------------
with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmpdir:
    print(f"[INFO] Using temporary dir {tmpdir} for masked images")

    for method_name, gen_dir in methods.items():
        print(f"\n[INFO] Evaluating {method_name}")
        gen_files = sorted(glob.glob(os.path.join(gen_dir, "*.jpg")))
        
        # Organize by mask
        mask_to_paths = {mask_idx: [] for mask_idx in range(TOTAL_MASKS)}
        for f in gen_files:
            parsed = parse_gen_filename(f)
            if parsed:
                id_, img_num, mask_idx = parsed
                if mask_idx in mask_to_paths and (id_, img_num) in gt_dict:
                    mask_to_paths[mask_idx].append((f, gt_dict[(id_, img_num)]))

        for mask_idx in range(TOTAL_MASKS):
            gen_tmp_paths = []
            real_tmp_paths = []
            for i, (gen_path, gt_path) in enumerate(tqdm(mask_to_paths[mask_idx],
                                                         desc=f"{method_name} mask {mask_idx}")):
                # Load and resize images
                gen_img = Image.open(gen_path).convert("RGB").resize((256,256))
                gt_img = Image.open(gt_path).convert("RGB").resize((256,256))
                # Save to temp dir
                gen_tmp = os.path.join(tmpdir, f"{method_name}_gen_{mask_idx}_{i:06d}.png")
                gt_tmp = os.path.join(tmpdir, f"{method_name}_gt_{mask_idx}_{i:06d}.png")
                gen_img.save(gen_tmp)
                gt_img.save(gt_tmp)
                gen_tmp_paths.append(gen_tmp)
                real_tmp_paths.append(gt_tmp)

            # Extract features
            gen_feats = compute_features_for_paths(gen_tmp_paths, cf_model)
            real_feats = compute_features_for_paths(real_tmp_paths, cf_model)

            # Compute bootstrap FID and KID
            fid_boot = bootstrap_fid_from_feats(gen_feats, real_feats, n_iter=BOOTSTRAP_ITERS)
            kid_boot = bootstrap_kid_from_feats(gen_feats, real_feats, n_iter=BOOTSTRAP_ITERS)

            # Save results
            all_results.append({
                "method": method_name,
                "mask_idx": mask_idx,
                "FID_mean": float(np.mean(fid_boot)) if fid_boot.size else np.nan,
                "FID_std": float(np.std(fid_boot)) if fid_boot.size else np.nan,
                "KID_mean": float(np.mean(kid_boot)) if kid_boot.size else np.nan,
                "KID_std": float(np.std(kid_boot)) if kid_boot.size else np.nan,
                "n_samples": len(gen_tmp_paths)
            })

# ---------------- SAVE RESULTS ----------------
results_df = pd.DataFrame(all_results)
results_df.to_csv(RESULT_CSV, index=False)
print(f"[INFO] Saved FID/KID summary CSV to {RESULT_CSV}")
print("\nSUMMARY:")
print(results_df.to_string(index=False))
