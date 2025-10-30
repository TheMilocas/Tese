import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch.nn as nn
from torch.nn import functional as F
from torchvision import transforms

import sys
sys.path.append("diffusers_new/src")

from diffusers import StableDiffusionControlNetInpaintPipeline, DDIMScheduler
from diffusers_new.src.diffusers.models.controlnets.controlnet1 import ControlNetModel
from backbones.iresnet import iresnet100 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CONTROLNET_PATH = "../../identity_controlnet_final"
EMB_FOLDER = "./FP_Creator/embeddings" 
OUTPUT_FOLDER = "./FP_Creator/generated"   
OCCLUDED_IMG = "./FP_Creator/occluded.png"
MASK_IMG = "./FP_Creator/mask.png"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

controlnet = ControlNetModel.from_pretrained(CONTROLNET_PATH, torch_dtype=torch.float32).to(device)

pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    controlnet=controlnet,
    torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    safety_checker=None,
    requires_safety_checker=False,
).to(device)

pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe.enable_model_cpu_offload()

image = Image.open(OCCLUDED_IMG).resize((512, 512)).convert("RGB")
mask = Image.open(MASK_IMG).resize((512, 512)).convert("L")

dtype = torch.float16 if device.type == "cuda" else torch.float32

class ARCFACE(nn.Module):
    def __init__(self, model_path: str, device: str = 'cuda'):
        super(ARCFACE, self).__init__()
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = iresnet100(pretrained=False)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device).eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = self.model(x.to(self.device))
            x = F.normalize(x, p=2, dim=1)
        return x

arcface_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../ARCFACE/models/R100_MS1MV3/backbone.pth"))
arcface = ARCFACE(arcface_model_path, device=device)

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

def preprocess_image(image_path_or_pil, device):
    if isinstance(image_path_or_pil, str):
        image = Image.open(image_path_or_pil).convert("RGB")
    else:
        image = image_path_or_pil.convert("RGB")
    return transform(image).unsqueeze(0).to(device)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


original_emb_path = "./FP_Creator/embeddings/5.npy"
if not os.path.exists(original_emb_path):
    raise FileNotFoundError(f"Original embedding not found: {original_emb_path}")

original_emb = np.load(original_emb_path)

similarities = {}

for i in range(1, 6):
    embedding = torch.randn(1, 512, dtype=dtype, device=device)  

    with torch.no_grad(), torch.autocast(device.type):
        generated_image = pipe(
            prompt="",
            image=image,
            mask_image=mask,
            control_image=embedding,
            controlnet_conditioning_scale=0.7,
            num_inference_steps=25,
            generator=torch.Generator(device).manual_seed(1000 + i),
        ).images[0]

    save_path = os.path.join(OUTPUT_FOLDER, f"{i}.png")
    generated_image.save(save_path)
    print(f"Saved generated image: {save_path}")

    gen_emb_tensor = preprocess_image(generated_image, device)
    gen_emb = arcface(gen_emb_tensor).squeeze(0).cpu().numpy()

    sim = cosine_similarity(gen_emb, original_emb)
    similarities[f"{i}.png"] = sim

print("\n Cosine similarities with original image (5.png):")
for k, v in similarities.items():
    print(f"{k}: {v:.4f}")
