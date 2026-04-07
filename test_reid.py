#!/usr/bin/env python3
"""
Re-ID test — shows live camera feed with persistent track IDs only.
No helmet classification, no violations, no dashboard.

Usage:
  python3 test_reid.py --url "rtsp://..."
  python3 test_reid.py  # uses Cam-102 by default
"""
import os
os.environ["ULTRALYTICS_OFFLINE"] = "1"

import argparse
import time
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

YOLO_MODEL_PATH = "/home/autonex/Autonex_Vigil/models/yolov8m_fp16.engine"
DEFAULT_URL     = "rtsp://admin:Autonex$2025@192.168.0.102:554/cam/realmonitor?channel=1&subtype=0"

PERSON_CONF      = 0.25
PERSON_CLASS     = 0
MIN_CROP_HEIGHT  = 30
MIN_CROP_WIDTH   = 15
MIN_ASPECT_RATIO = 0.0   # seated people can be wider than tall
MAX_ASPECT_RATIO = 5.5
BBOX_PAD_X       = 12
EXPIRY_FRAMES    = 20
MAX_MATCH_DIST   = 250
EMA_ALPHA        = 0.2
WEIGHT_APPEARANCE = 40
WEIGHT_IOU        = 40
WEIGHT_SPATIAL    = 10
WEIGHT_SIZE       = 10

# Assign a consistent color per track ID
def _id_color(tid):
    np.random.seed(tid * 37)
    return tuple(int(x) for x in np.random.randint(80, 255, 3))


class FeatureExtractor:
    def __init__(self, device):
        self.device = device
        self.model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
        self.model.classifier = torch.nn.Identity()
        self.model.eval().to(device)
        self.tf = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])

    @torch.no_grad()
    def extract(self, crop_bgr):
        if crop_bgr is None or crop_bgr.size == 0: return None
        t = self.tf(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)
        return F.normalize(self.model(t).squeeze(0), dim=0)


class HybridTracker:
    def __init__(self):
        self.tracks = OrderedDict()
        self.next_id = 1

    def _iou(self, a, b):
        x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
        i=max(0,x2-x1)*max(0,y2-y1)
        return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-6)

    def update(self, embs, bboxes, fid):
        if not bboxes:
            self._expire(); return []
        dets = []
        for i, b in enumerate(bboxes):
            cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2; w=b[2]-b[0]; h=b[3]-b[1]
            occ = any(self._iou(b, bboxes[j])>0.15 for j in range(len(bboxes)) if j!=i)
            dets.append({"cx":cx,"cy":cy,"w":w,"h":h,"bbox":b,"occ":occ})

        tids = list(self.tracks.keys())
        nd, nt = len(bboxes), len(tids)
        if nt == 0:
            return [(self._new(embs[i],dets[i],fid), True, bboxes[i]) for i in range(nd)]

        BIG = 1e6
        C = np.full((nd, nt), BIG)
        for di in range(nd):
            d = dets[di]
            for ti, tid in enumerate(tids):
                t = self.tracks[tid]
                px=t["cx"]+(t["vx"] or 0); py=t["cy"]+(t["vy"] or 0)
                dist = np.sqrt((d["cx"]-px)**2+(d["cy"]-py)**2)
                if dist > MAX_MATCH_DIST: continue
                cs = 0.5
                e = t.get("clean_emb", t["emb"])
                if embs[di] is not None and e is not None:
                    cs = float(F.cosine_similarity(embs[di].unsqueeze(0), e.unsqueeze(0)))
                iou = self._iou(d["bbox"], t["bbox"])
                sz = min(t["w"]*t["h"], d["w"]*d["h"])/(max(t["w"]*t["h"], d["w"]*d["h"])+1e-6)
                C[di,ti] = WEIGHT_SPATIAL*(dist/MAX_MATCH_DIST)+WEIGHT_APPEARANCE*(1-cs)+WEIGHT_SIZE*(1-sz)-WEIGHT_IOU*iou

        ri, ci = linear_sum_assignment(C)
        md, mt = set(), set()
        res = [None]*nd
        for di, ti in zip(ri, ci):
            if C[di,ti] >= BIG*0.5: continue
            tid=tids[ti]; md.add(di); mt.add(ti)
            t=self.tracks[tid]; d=dets[di]
            t["vx"]=d["cx"]-t["cx"]; t["vy"]=d["cy"]-t["cy"]
            t["cx"]=d["cx"]; t["cy"]=d["cy"]; t["w"]=d["w"]; t["h"]=d["h"]
            t["bbox"]=d["bbox"]; t["last_seen"]=fid; t["age"]=0
            if embs[di] is not None and t["emb"] is not None:
                t["emb"]=F.normalize((1-EMA_ALPHA)*t["emb"]+EMA_ALPHA*embs[di], dim=0)
                if not d["occ"]:
                    t["clean_emb"] = embs[di] if t["clean_emb"] is None else F.normalize(0.9*t["clean_emb"]+0.1*embs[di], dim=0)
            res[di]=(tid, False, d["bbox"])

        for di in range(nd):
            if di not in md:
                res[di]=(self._new(embs[di],dets[di],fid), True, bboxes[di])
        for ti, tid in enumerate(tids):
            if ti not in mt: self.tracks[tid]["age"]+=1
        self._expire()
        return res

    def _new(self, emb, d, fid):
        tid=self.next_id; self.next_id+=1
        self.tracks[tid]={"emb":emb,"clean_emb":emb if not d["occ"] else None,
            "cx":d["cx"],"cy":d["cy"],"w":d["w"],"h":d["h"],"bbox":d["bbox"],
            "vx":None,"vy":None,"last_seen":fid,"age":0}
        return tid

    def _expire(self):
        for t in [k for k,v in self.tracks.items() if v["age"]>EXPIRY_FRAMES]:
            del self.tracks[t]


def valid_person(b):
    w=b[2]-b[0]; h=b[3]-b[1]
    if h<MIN_CROP_HEIGHT or w<MIN_CROP_WIDTH: return False
    a=h/(w+1e-6)
    return MIN_ASPECT_RATIO<=a<=MAX_ASPECT_RATIO


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=DEFAULT_URL)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    yolo = YOLO(YOLO_MODEL_PATH)
    fe   = FeatureExtractor(device)
    tracker = HybridTracker()

    cap = cv2.VideoCapture(a.url)
    if not cap.isOpened():
        print("Failed to open stream"); exit(1)
    print("Stream opened. Press Q to quit.")
    print("Watch the IDs — if Re-ID is working, the same person keeps the same ID and color.")

    fid = 0
    ft = time.time(); fn = 0; fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret: continue
        fid += 1
        H, W = frame.shape[:2]

        # FPS counter
        fn += 1
        if fn >= 10:
            fps = fn / max(time.time()-ft, 0.001)
            ft = time.time(); fn = 0

        # YOLO person detection
        res = yolo(frame, conf=PERSON_CONF, classes=[PERSON_CLASS], verbose=False)
        bboxes = []
        if res[0].boxes is not None:
            for box in res[0].boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                x1,y1 = max(0,x1-BBOX_PAD_X), max(0,y1)
                x2,y2 = min(W,x2+BBOX_PAD_X), min(H,y2)
                if valid_person((x1,y1,x2,y2)):
                    bboxes.append((x1,y1,x2,y2))  # no edge density check here

        # Re-ID + tracking
        embs = [fe.extract(frame[b[1]:b[3],b[0]:b[2]]) for b in bboxes]
        tracks = tracker.update(embs, bboxes, fid)

        # Draw
        out = frame.copy()
        for (tid, is_new, (x1,y1,x2,y2)) in tracks:
            col = _id_color(tid)
            thickness = 3 if is_new else 2
            cv2.rectangle(out, (x1,y1), (x2,y2), col, thickness)
            label = f"ID:{tid} {'NEW' if is_new else ''}"
            (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1-th-6), (x1+tw+4, y1), col, -1)
            cv2.putText(out, label, (x1+2, y1-3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        cv2.putText(out, f"FPS:{fps:.1f} | Tracked:{len(tracker.tracks)} | Detected:{len(bboxes)}",
                    (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 1)
        cv2.imshow("Re-ID Test", cv2.resize(out, (960, 540)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
