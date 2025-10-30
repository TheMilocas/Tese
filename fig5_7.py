import sys
import os
import torch
import numpy as np
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from torch.nn import functional as F
from backbones.iresnet import iresnet100
import pandas as pd


class ARCFACE(nn.Module):
    def __init__(self, model_path: str, device: str = 'cuda'):
        super(ARCFACE, self).__init__()
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        self.model = iresnet100(pretrained=False)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = self.model(x.to(self.device))
            x = F.normalize(x, p=2, dim=1)
        return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Path to pretrained ArcFace backbone
arcface_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "ARCFACE/models/R100_MS1MV3/backbone.pth"))
arcface = ARCFACE(arcface_model_path)

# Preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0).to(device)

def cosine_similarity(a, b):
    """Compute cosine similarity between two embeddings."""
    a = a.view(-1)
    b = b.view(-1)
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


if __name__ == "__main__":
    # Folders containing image sets
    base_dir = os.path.dirname(__file__)
    
    folders = {
        "original": os.path.abspath(os.path.join(base_dir, "ControlNet_plus_plus/train/COMPARE_PVA/images")),
        "controlnet": os.path.abspath(os.path.join(base_dir, "ControlNet_plus_plus/train/COMPARE_PVA/output_controlnet_new_common")),
        "pva": os.path.abspath(os.path.join(base_dir, "PVA-CelebAHQ-IDI/results_fpip_small_1/Inpaint_Cross_common")),
        "base": os.path.abspath(os.path.join(base_dir, "ControlNet_plus_plus/train/COMPARE_PVA/output_base_new_common")),
    }


    for f in folders.values():
        if not os.path.isdir(f):
            raise FileNotFoundError(f"Folder not found: {f}")

    # Get list of all original images
    originals = [f for f in os.listdir(folders["original"]) if f.lower().endswith((".jpg", ".png"))]
    originals.sort()

    results = { "controlnet": [], "pva": [], "base": [] }

    print(f"\nProcessing {len(originals)} original images...\n")

    for orig_name in tqdm(originals, desc="Computing similarities"):
        orig_id = os.path.splitext(orig_name)[0]  # e.g. 2124_10194
        orig_path = os.path.join(folders["original"], orig_name)

        # Get embedding for original image
        orig_tensor = preprocess_image(orig_path)
        emb_orig = arcface(orig_tensor).cpu()

        # Loop through each generated folder
        for gen_name in ["controlnet", "pva", "base"]:
            gen_folder = folders[gen_name]

            # Find corresponding 0,1,2 versions
            gen_variants = [
                os.path.join(gen_folder, f)
                for f in os.listdir(gen_folder)
                if f.startswith(orig_id + "_") and f.lower().endswith((".jpg", ".png"))
            ]
            gen_variants.sort()

            # Compute cosine similarity for each variant
            for gen_path in gen_variants:
                gen_tensor = preprocess_image(gen_path)
                emb_gen = arcface(gen_tensor).cpu()

                sim = cosine_similarity(emb_orig.squeeze(0), emb_gen.squeeze(0))

                results[gen_name].append({
                    "original": orig_name,
                    "generated": os.path.basename(gen_path),
                    "cosine_similarity": sim
                })

    # --- Summary ---
    print("\n=== Cosine Similarity Results (Averages) ===")
    for gen_name, sims in results.items():
        if not sims:
            continue
        avg_cos = np.mean([r["cosine_similarity"] for r in sims])
        print(f"{gen_name}: {avg_cos:.4f} (from {len(sims)} images)")

    # Save all results to CSV
    all_rows = []
    for gen_name, sims in results.items():
        for r in sims:
            all_rows.append({
                "approach": gen_name,
                "original": r["original"],
                "generated": r["generated"],
                "cosine_similarity": r["cosine_similarity"],
            })

    df = pd.DataFrame(all_rows)
    out_csv = os.path.join(base_dir, "cosine_similarity_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved detailed results to: {out_csv}\n")
