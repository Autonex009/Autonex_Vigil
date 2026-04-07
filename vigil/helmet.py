"""ViT helmet classifier — TensorRT FP32 engine."""
import logging
import os

import cv2
import torch
from torchvision import transforms
from PIL import Image

from .config import VIT_MODEL_PATH, CROP_PAD, HEAD_MARGIN, MIN_HELMET_CROP_H, HELMET_CONF_MIN

log = logging.getLogger("pipeline")


class HelmetClassifier:
    _LABELS = {0: "helmet", 1: "no_helmet"}

    def __init__(self, device: str):
        self._ready = False
        if not os.path.isfile(VIT_MODEL_PATH):
            log.warning("[Helmet] Engine not found: %s", VIT_MODEL_PATH)
            return

        import tensorrt as trt
        logger = trt.Logger(trt.Logger.WARNING)
        with open(VIT_MODEL_PATH, "rb") as f:
            engine_data = f.read()
        with trt.Runtime(logger) as rt:
            self._engine = rt.deserialize_cuda_engine(engine_data)
        self._ctx = self._engine.create_execution_context()

        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self._ready = True
        log.info("[Helmet] TRT engine loaded: %s", VIT_MODEL_PATH)

    @torch.no_grad()
    def classify(self, frame, x1: int, y1: int, x2: int, y2: int,
                 prev_label: str = "unknown", head_visible: bool = True):
        """
        Classify helmet on a person crop.

        Skips inference (returns prev_label) if:
          - engine not loaded
          - head likely cut off by frame top (y1 < HEAD_MARGIN)
          - crop too small / person too distant (height < MIN_HELMET_CROP_H)
          - confidence below HELMET_CONF_MIN

        Returns ("unknown", 0.0) if head_visible=False (pose says head not in view).
        Returns (label, confidence).
        """
        if not self._ready:
            return "helmet", 0.0

        # Pose-based head visibility: if head is turned away / not visible, stay unknown
        if not head_visible:
            return "unknown", 0.0

        head_geom_ok = y1 >= HEAD_MARGIN and (y2 - y1) >= MIN_HELMET_CROP_H
        if not head_geom_ok:
            return prev_label, 0.0

        H, W = frame.shape[:2]
        c = frame[max(0, y1 - CROP_PAD):min(H, y2 + CROP_PAD),
                  max(0, x1 - CROP_PAD):min(W, x2 + CROP_PAD)]
        if c.size == 0:
            return prev_label, 0.0

        img = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
        inp = self.tf(img).unsqueeze(0).float().cuda()
        out = torch.zeros(1, 2, dtype=torch.float32, device="cuda")

        self._ctx.set_tensor_address("pixel_values", int(inp.data_ptr()))
        self._ctx.set_tensor_address("logits",       int(out.data_ptr()))
        self._ctx.execute_v2([int(inp.data_ptr()), int(out.data_ptr())])

        p    = torch.softmax(out.float()[0], dim=0)
        idx  = int(p.argmax())
        conf = float(p[idx])

        predicted = self._LABELS[idx]
        if conf < HELMET_CONF_MIN:
            # Low confidence — strict to flag, lenient to clear:
            # if model says "helmet" and person was previously flagged, clear them
            if predicted == "helmet" and prev_label == "no_helmet":
                return "helmet", conf
            return prev_label, conf
        return predicted, conf
