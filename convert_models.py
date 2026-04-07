#!/usr/bin/env python3
"""
Convert all .pt models to TensorRT FP16 .engine files.

Models:
  1. yolov8m.pt          -> models/yolov8m_fp16.engine       (auto-downloaded)
  2. customyolobest.pt   -> models/customyolobest_fp16.engine
  3. vit_helmet_best.pt  -> models/vit_helmet_fp16.engine    (ONNX -> TRT)

Usage:
  python convert_models.py
"""

import os
import sys

os.environ["ULTRALYTICS_OFFLINE"] = "0"   # allow download of yolov8m.pt
os.environ["TRANSFORMERS_OFFLINE"] = "1"
# Disable ultralytics auto-install: onnxruntime-gpu has no aarch64 PyPI wheel on Jetson.
# onnx + onnxslim are pre-installed manually; onnxruntime-gpu comes via JetPack.
os.environ["YOLO_AUTOINSTALL"] = "0"

MODELS_DIR = "/home/autonex/Autonex_Vigil/models"


# ── 1 & 2. YOLO models via ultralytics export ─────────────────────────────────

def convert_yolo(pt_path: str, out_name: str):
    from ultralytics import YOLO
    print(f"\n[YOLO] Exporting {pt_path} -> {out_name} ...")
    model = YOLO(pt_path)
    model.export(format="engine", half=True, device=0, imgsz=640)
    # ultralytics saves the engine next to the .pt file
    generated = pt_path.replace(".pt", ".engine")
    dest = os.path.join(MODELS_DIR, out_name)
    if os.path.exists(generated) and generated != dest:
        os.rename(generated, dest)
        print(f"[YOLO] Saved -> {dest}")
    elif os.path.exists(dest):
        print(f"[YOLO] Engine already at {dest}")
    else:
        print(f"[YOLO] ERROR: expected engine not found at {generated}")
        sys.exit(1)


# ── 3. ViT: PyTorch -> ONNX -> TensorRT ───────────────────────────────────────

def convert_vit(pt_path: str, out_name: str):
    import torch
    import tensorrt as trt
    import numpy as np
    from transformers import ViTForImageClassification, ViTConfig

    onnx_path = os.path.join(MODELS_DIR, "vit_helmet_tmp.onnx")
    engine_path = os.path.join(MODELS_DIR, out_name)

    # -- Load PyTorch model
    print(f"\n[ViT] Loading {pt_path} ...")
    config = ViTConfig(num_labels=2)
    # Force eager attention: SDPA causes TypeError in torch.onnx.export (PyTorch 2.5 tracing)
    config._attn_implementation = "eager"
    model = ViTForImageClassification(config)
    state = torch.load(pt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    # -- Export to ONNX
    print(f"[ViT] Exporting to ONNX -> {onnx_path} ...")
    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(
        model,
        {"pixel_values": dummy},
        onnx_path,
        opset_version=17,
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
    )
    print("[ViT] ONNX export done.")

    # -- Build TensorRT FP16 engine
    print(f"[ViT] Building TensorRT FP16 engine -> {engine_path} ...")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("  ONNX parse error:", parser.get_error(i))
            sys.exit(1)

    config_trt = builder.create_builder_config()
    # FP32 intentional: ViT LayerNorm + softmax lose accuracy in FP16,
    # causing binary helmet/no_helmet predictions to flip.
    config_trt.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2 GB

    # Fixed batch size of 1
    profile = builder.create_optimization_profile()
    profile.set_shape("pixel_values", (1, 3, 224, 224), (1, 3, 224, 224), (1, 3, 224, 224))
    config_trt.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config_trt)
    if serialized is None:
        print("[ViT] ERROR: TensorRT engine build failed.")
        sys.exit(1)

    with open(engine_path, "wb") as f:
        f.write(serialized)

    os.remove(onnx_path)
    print(f"[ViT] Engine saved -> {engine_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. yolov8m (downloaded automatically by ultralytics if not present)
    yolov8m_pt = os.path.join(MODELS_DIR, "yolov8m.pt")
    if not os.path.exists(yolov8m_pt):
        print("[YOLO] yolov8m.pt not found locally, ultralytics will download it...")
    convert_yolo(yolov8m_pt if os.path.exists(yolov8m_pt) else "yolov8m.pt",
                 "yolov8m_fp16.engine")

    # 2. Custom ladder detector
    convert_yolo(os.path.join(MODELS_DIR, "customyolobest.pt"),
                 "customyolobest_fp16.engine")

    # 3. ViT helmet classifier (FP32 — FP16 causes prediction flips on binary classifier)
    convert_vit(os.path.join(MODELS_DIR, "vit_helmet_best.pt"),
                "vit_helmet_fp32.engine")

    print("\n✓ All models converted successfully.")
    print(f"  Engines are in: {MODELS_DIR}/")
