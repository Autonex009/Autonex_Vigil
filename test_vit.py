"""
Quick test of vit_helmet_fp16.engine on collected_ids images.
Usage: python test_vit.py
"""
import os
import cv2
import torch
import tensorrt as trt
from torchvision import transforms
from PIL import Image

ENGINE_PATH = "/home/autonex/Desktop/FINSAFE/main/models/vit_helmet_fp16.engine"
IMG_DIR     = "/home/autonex/Desktop/safe/safety/collected_ids"
LABELS      = {0: "helmet", 1: "no_helmet"}

# ── Load engine (same as detector.py) ─────────────────────────────────────────
logger = trt.Logger(trt.Logger.WARNING)
with open(ENGINE_PATH, "rb") as f:
    engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
ctx = engine.create_execution_context()
in_idx  = engine.get_binding_index("pixel_values")
out_idx = engine.get_binding_index("logits")

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def classify(img_path):
    frame = cv2.imread(img_path)
    if frame is None:
        return None, 0.0
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inp = tf(img).unsqueeze(0).half().cuda()
    out = torch.zeros(1, 2, dtype=torch.float16, device="cuda")
    bindings = [None, None]
    bindings[in_idx]  = int(inp.data_ptr())
    bindings[out_idx] = int(out.data_ptr())
    ctx.execute_v2(bindings)
    p = torch.softmax(out.float()[0], dim=0)
    i = int(p.argmax())
    return LABELS[i], float(p[i])

# ── Run on all images ──────────────────────────────────────────────────────────
images = sorted([f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

helmet_count    = 0
no_helmet_count = 0
low_conf        = []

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
