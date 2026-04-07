"""MobileNetV3 Re-ID feature extractor + Hybrid tracker (appearance + IoU + spatial + size)."""
from __future__ import annotations
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from scipy.optimize import linear_sum_assignment

from .config import (
    EXPIRY_FRAMES, MAX_MATCH_DIST, EMA_ALPHA,
    WEIGHT_APPEARANCE, WEIGHT_IOU, WEIGHT_SPATIAL, WEIGHT_SIZE,
)


class FeatureExtractor:
    def __init__(self, device: str):
        self.device = device
        self.model  = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
        self.model.classifier = torch.nn.Identity()
        self.model.eval().to(device)
        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def extract(self, crop_bgr):
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        t = self.tf(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)
        return F.normalize(self.model(t).squeeze(0), dim=0)


class HybridTracker:
    def __init__(self):
        self.tracks  = OrderedDict()
        self.next_id = 1

    def _iou(self, a, b):
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        i  = max(0, x2 - x1) * max(0, y2 - y1)
        return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-6)

    def update(self, embs, bboxes, fid):
        if not bboxes:
            self._expire()
            return []

        dets = []
        for i, b in enumerate(bboxes):
            cx = (b[0]+b[2])/2; cy = (b[1]+b[3])/2
            w  = b[2]-b[0];     h  = b[3]-b[1]
            occ = any(self._iou(b, bboxes[j]) > 0.15 for j in range(len(bboxes)) if j != i)
            dets.append({"cx": cx, "cy": cy, "w": w, "h": h, "bbox": b, "occ": occ})

        tids = list(self.tracks.keys())
        nd, nt = len(bboxes), len(tids)

        if nt == 0:
            return [(self._new(embs[i], dets[i], fid), True, bboxes[i]) for i in range(nd)]

        BIG = 1e6
        C   = np.full((nd, nt), BIG)
        for di in range(nd):
            d = dets[di]
            for ti, tid in enumerate(tids):
                t  = self.tracks[tid]
                px = t["cx"] + (t["vx"] or 0)
                py = t["cy"] + (t["vy"] or 0)
                dist = np.sqrt((d["cx"]-px)**2 + (d["cy"]-py)**2)
                if dist > MAX_MATCH_DIST:
                    continue
                cs  = 0.5
                e   = t.get("clean_emb", t["emb"])
                if embs[di] is not None and e is not None:
                    cs = float(F.cosine_similarity(embs[di].unsqueeze(0), e.unsqueeze(0)))
                iou = self._iou(d["bbox"], t["bbox"])
                sz  = min(t["w"]*t["h"], d["w"]*d["h"]) / (max(t["w"]*t["h"], d["w"]*d["h"]) + 1e-6)
                C[di, ti] = (WEIGHT_SPATIAL  * (dist / MAX_MATCH_DIST)
                           + WEIGHT_APPEARANCE * (1 - cs)
                           + WEIGHT_SIZE       * (1 - sz)
                           - WEIGHT_IOU        * iou)

        ri, ci = linear_sum_assignment(C)
        md, mt = set(), set()
        res    = [None] * nd

        for di, ti in zip(ri, ci):
            if C[di, ti] >= BIG * 0.5:
                continue
            tid = tids[ti]; md.add(di); mt.add(ti)
            t   = self.tracks[tid]; d = dets[di]
            t["vx"] = d["cx"] - t["cx"]; t["vy"] = d["cy"] - t["cy"]
            t["cx"] = d["cx"]; t["cy"] = d["cy"]
            t["w"]  = d["w"];  t["h"]  = d["h"]
            t["bbox"] = d["bbox"]; t["last_seen"] = fid; t["age"] = 0
            if embs[di] is not None and t["emb"] is not None:
                t["emb"] = F.normalize((1 - EMA_ALPHA) * t["emb"] + EMA_ALPHA * embs[di], dim=0)
                if not d["occ"]:
                    t["clean_emb"] = (embs[di] if t["clean_emb"] is None
                                      else F.normalize(0.9 * t["clean_emb"] + 0.1 * embs[di], dim=0))
            res[di] = (tid, False, d["bbox"])

        for di in range(nd):
            if di not in md:
                res[di] = (self._new(embs[di], dets[di], fid), True, bboxes[di])
        for ti, tid in enumerate(tids):
            if ti not in mt:
                self.tracks[tid]["age"] += 1
        self._expire()
        return res

    def _new(self, emb, d, fid):
        tid = self.next_id; self.next_id += 1
        self.tracks[tid] = {
            "emb": emb,
            "clean_emb": emb if not d["occ"] else None,
            "cx": d["cx"], "cy": d["cy"],
            "w":  d["w"],  "h":  d["h"],
            "bbox": d["bbox"],
            "vx": None, "vy": None,
            "last_seen": fid, "age": 0,
        }
        return tid

    def _expire(self):
        for tid in [k for k, v in self.tracks.items() if v["age"] > EXPIRY_FRAMES]:
            del self.tracks[tid]
