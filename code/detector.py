import os
import logging

import cv2
import torch
import tensorrt as trt
from torchvision import transforms
from PIL import Image

from config import VIT_MODEL_PATH, CROP_PAD

log = logging.getLogger("pipeline")


class HelmetClassifier:
    """TensorRT FP16 inference for ViT helmet classifier engine."""

    _LABELS = {0: "helmet", 1: "no_helmet"}

    def __init__(self, device):
        self._ready = False
        if not os.path.isfile(VIT_MODEL_PATH):
            log.warning("ViT engine not found: %s", VIT_MODEL_PATH); return

        logger = trt.Logger(trt.Logger.WARNING)
        with open(VIT_MODEL_PATH, "rb") as f:
            engine_data = f.read()
        with trt.Runtime(logger) as rt:
            self._engine = rt.deserialize_cuda_engine(engine_data)
        self._ctx = self._engine.create_execution_context()

        self._in_idx  = self._engine.get_binding_index("pixel_values")
        self._out_idx = self._engine.get_binding_index("logits")

        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
        self._ready = True
        log.info("TRT ViT loaded: %s", VIT_MODEL_PATH)

    @torch.no_grad()
    def classify(self, frame, x1, y1, x2, y2):
        if not self._ready: return "helmet", 0.0
        H, W = frame.shape[:2]
        c = frame[max(0,y1-CROP_PAD):min(H,y2+CROP_PAD),
                  max(0,x1-CROP_PAD):min(W,x2+CROP_PAD)]
        if c.size == 0: return "helmet", 0.0

        img = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
        inp = self.tf(img).unsqueeze(0).half().cuda()
        out = torch.zeros(1, 2, dtype=torch.float16, device="cuda")

        bindings = [None, None]
        bindings[self._in_idx]  = int(inp.data_ptr())
        bindings[self._out_idx] = int(out.data_ptr())
        self._ctx.execute_v2(bindings)

        p = torch.softmax(out.float()[0], dim=0)
        i = int(p.argmax())
        return self._LABELS[i], float(p[i])
