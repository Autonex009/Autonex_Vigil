"""
Test helmet classification guards on collected_ids crops.
Shows per-image: size, whether guard would skip it, and ViT prediction.
Usage: python test_guards.py
"""
import os
import cv2
import torch
from torchvision import transforms
from transformers import ViTForImageClassification, ViTConfig
from PIL import Image

PT_PATH         = "/home/autonex/Autonex_Vigil/models/vit_helmet_best.pt"
IMG_DIR         = "/home/autonex/Autonex_Vigil/collected_ids"
LABELS          = {0: "helmet", 1: "no_helmet"}
MIN_HELMET_CROP_H = 80   # same as multi_camera.py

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

# ── Run ────────────────────────────────────────────────────────────────────────
images = sorted([f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg",".jpeg",".png"))])

total = skipped = helmet_count = no_helmet_count = 0
skipped_list = []
false_alert_prevented = []

print(f"{'Image':<28} {'WxH':>9}  {'Guard':<8} {'Label':<12} {'Conf':>6}")
print("-" * 70)

for fname in images:
    path = os.path.join(IMG_DIR, fname)
    img  = cv2.imread(path)
    if img is None:
        continue
    h, w = img.shape[:2]
    total += 1

    # Note: HEAD_MARGIN check requires y1 in the original frame — not testable on crops.
    # MIN_HELMET_CROP_H: crop height is the image height here.
    if h < MIN_HELMET_CROP_H:
        skipped += 1
        skipped_list.append((fname, w, h))
        print(f"{fname:<28} {w:>4}x{h:<4}  {'SKIP-SZ':<8} {'—':<12} {'—':>6}")
        continue

    label, conf = classify(path)
    if label is None:
        continue

    marker = " <<<" if label == "no_helmet" else ""
    print(f"{fname:<28} {w:>4}x{h:<4}  {'OK':<8} {label:<12} {conf:>6.1%}{marker}")

    if label == "helmet":
        helmet_count += 1
    else:
        no_helmet_count += 1

print("-" * 70)
print(f"Total: {total}  |  skipped (too small): {skipped}  |  helmet: {helmet_count}  |  no_helmet: {no_helmet_count}")

if skipped_list:
    print(f"\nSkipped crops (height < {MIN_HELMET_CROP_H}px):")
    for fname, w, h in skipped_list:
        print(f"  {fname:<28}  {w}x{h}")
