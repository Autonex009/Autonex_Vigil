"""
Quick test of vit_helmet_best.pt on collected_ids images.
Usage: python test_vit_pt.py
"""
import os
import cv2
import torch
from torchvision import transforms
from transformers import ViTForImageClassification, ViTConfig
from PIL import Image

PT_PATH = "/home/autonex/Autonex_Vigil/models/vit_helmet_best.pt"
IMG_DIR = "/home/autonex/Autonex_Vigil/collected_ids"
LABELS  = {0: "helmet", 1: "no_helmet"}

# ── Load model ─────────────────────────────────────────────────────────────────
config = ViTConfig(num_labels=2)
config._attn_implementation = "eager"
model  = ViTForImageClassification(config)
model.load_state_dict(torch.load(PT_PATH, map_location="cpu"))
model.eval().cuda()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

@torch.no_grad()
def classify(img_path):
    frame = cv2.imread(img_path)
    if frame is None:
        return None, 0.0
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inp = tf(img).unsqueeze(0).cuda()
    out = model(pixel_values=inp).logits
    p   = torch.softmax(out[0], dim=0)
    i   = int(p.argmax())
    return LABELS[i], float(p[i])

# ── Run on all images ──────────────────────────────────────────────────────────
images = sorted([f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

helmet_count    = 0
no_helmet_count = 0
low_conf        = []
mismatches      = []

print(f"{'Image':<30} {'Label':<12} {'Conf':>6}")
print("-" * 52)

for fname in images:
    path = os.path.join(IMG_DIR, fname)
    label, conf = classify(path)
    if label is None:
        continue
    marker = " <<<" if label == "no_helmet" else ""
    print(f"{fname:<30} {label:<12} {conf:>6.1%}{marker}")
    if label == "helmet":
        helmet_count += 1
    else:
        no_helmet_count += 1
    if conf < 0.70:
        low_conf.append((fname, label, conf))

print("-" * 52)
print(f"Total: {len(images)}  |  helmet: {helmet_count}  |  no_helmet: {no_helmet_count}")
if low_conf:
    print(f"\nLow confidence (<70%) predictions ({len(low_conf)}):")
    for fname, label, conf in low_conf:
        print(f"  {fname:<30} {label:<12} {conf:.1%}")
