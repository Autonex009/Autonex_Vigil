#!/usr/bin/env python3
from __future__ import annotations
"""
Multi-Camera Safety Pipeline v2
=================================
9 streams (3 cameras x3) | MobileNetV3 Re-ID | ViT Helmet | Vehicle Proximity
Dashboard POST on state change | Speaker queue <= 1 | Pan detection (PTZ)

Usage:
  python3 multi_cam.py                          # 3 cameras
  python3 multi_cam.py --multiply 3             # 9 streams (stress test)
  python3 multi_cam.py --multiply 3 --display   # 9 streams with preview
  python3 multi_cam.py --display                # 3 cameras with preview

Requires: ultralytics, torch, torchvision, scipy, requests, opencv-python,
          transformers, numpy, Pillow
"""
import os
os.environ["ULTRALYTICS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import argparse
import base64
import json
import os
import sys
import socket
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
import platform
from collections import OrderedDict
from datetime import datetime, timezone

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
import tensorrt as trt
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("pipeline")


# ===============================================================
#  CONFIG
# ===============================================================

# Models
YOLO_MODEL_PATH   = "/home/autonex/Autonex_Vigil/models/yolov8m_fp16.engine"
VIT_MODEL_PATH    = "/home/autonex/Autonex_Vigil/models/vit_helmet_fp32.engine"
LADDER_MODEL_PATH = "/home/autonex/Autonex_Vigil/models/customyolobest_fp16.engine"

# Dashboard API
API_BASE_URL = "https://thermax-safety.autonexai360.com"
API_TOKEN    = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0eXAiOiJqZXRzb24iLCJzdWIiOiJiZmU5YWU1OS0yYmM3LTQ0YjAtYjExZi1kNjRmYTEyNzJjMmYiLCJpYXQiOjE3NzQyNzEyNTB9.zVd6Mor0q2madVjSClaS1ebghyjhSKdmJ3ynJyorSiU"

# Camera UUIDs
# Camera UUIDs
CAMERA_IDS = [
    "f7f75ff5-d382-416b-84ab-7acbd9485a6f",
    "4d6ce624-a211-42e2-95f2-dd1099a794cf",
    #"6df3e38d-328b-4aec-a5e6-b68d6d5f7efd",
]

# RTSP streams
CAMERAS = [
    {"id_idx": 0, "url": "rtsp://admin:Autonex$2025@192.168.0.204:554/cam/realmonitor?channel=1&subtype=0", "name": "Cam-100"},
    {"id_idx": 1, "url": "rtsp://admin:Autonex$2025@192.168.0.102:554/cam/realmonitor?channel=1&subtype=0", "name": "Cam-102"},
    {"id_idx": 2, "url": "rtsp://admin:Autonex$2025@192.168.0.117:554/Streaming/Channels/101", "name": "Cam-117"},
]

# ESP32 Speaker — per camera mapping (one speaker per camera area)
# Format: camera_name -> ESP32 IP
# Cameras without a mapping will have no speaker
ESP32_CAMERA_MAP = {
    "Cam-100": "192.168.0.62",
    "Cam-102": "192.168.0.62",
    # "Cam-117": "192.168.0.62",
}
ESP32_PORT           = 5000
SOUND_MAP            = {"NO_HELMET": "PLAY:1", "CRANE": "PLAY:2", "HEIGHT_HARNESS": "PLAY:3"}
ALERT_CLIP_DURATION  = 4   # seconds — ESP32 sends OK immediately, so we sleep for clip length

# Priority order: higher index = higher priority (played first)
SOUND_PRIORITY = ["NO_HELMET", "HEIGHT_HARNESS", "CRANE"]
# Detection thresholds
PERSON_CONF     = 0.25
VEHICLE_CONF    = 0.40
HELMET_CONF_MIN = 0.75
PERSON_CLASS    = 0
VEHICLE_CLASSES = [2, 5, 7]
SAFETY_MARGIN   = 130
CROP_PAD        = 40

# Tracker
EXPIRY_FRAMES     = 20
MAX_MATCH_DIST    = 250
EMA_ALPHA         = 0.2
WEIGHT_APPEARANCE = 40
WEIGHT_IOU        = 40
WEIGHT_SPATIAL    = 10
WEIGHT_SIZE       = 10

# Detection filters
MIN_CROP_HEIGHT  = 60
MIN_CROP_WIDTH   = 25
MIN_ASPECT_RATIO = 1.0
MAX_ASPECT_RATIO = 5.5
MIN_EDGE_DENSITY = 0.03

# Helmet classification guards
HEAD_MARGIN       = 30   # px — skip helmet if top of bbox is within this many px of frame top
MIN_HELMET_CROP_H = 80   # px — skip helmet if person crop height is smaller than this

# Pan detection
PAN_THRESHOLD       = 3.0
PAN_CONSECUTIVE     = 4
PAN_STOP_FRAMES     = 3
SCENE_CHANGE_THRESH = 30

# Processing
HEARTBEAT_SEC    = 30
SNAPSHOT_MAX_W   = 640
SNAPSHOT_QUALITY = 60

VEHICLE_LABELS = {2: "Car", 5: "Bus", 7: "Truck"}

# Ladder detection
LADDER_CONF          = 0.70
LADDER_MAX_AREA_FRAC = 0.10   # discard if bbox > 10% of frame
LADDER_CLASS         = 82

# Bbox widening (horizontal only, applied to person detections)
BBOX_PAD_X = 12

# Height detection (from elevation ratio pipeline)
ELEVATION_RATIO_THRESHOLD = 2.8   # foot_y / bbox_height; lower = elevated
MIN_BODY_HEIGHT_FOR_CHECK = 60    # ignore tiny/far-away detections


# ===============================================================
#  API CLIENT
# ===============================================================

_api = requests.Session()
_api.headers.update({
    "Authorization": "Bearer " + API_TOKEN,
    "Content-Type": "application/json",
    "User-Agent": "JetsonEdgeClient/1.0",
    "Accept": "application/json",
})

def _frame_to_b64(frame):
    h, w = frame.shape[:2]
    if w > SNAPSHOT_MAX_W:
        s = SNAPSHOT_MAX_W / w
        frame = cv2.resize(frame, (SNAPSHOT_MAX_W, int(h * s)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, SNAPSHOT_QUALITY])
    return base64.b64encode(buf).decode("utf-8") if ok else ""

def api_send_violation(annotated_frame, camera_id, total_people, detections):
    if not detections or API_TOKEN == "paste-your-jwt-here":
        return
    body = {
        "cameraId": camera_id,
        "occurredAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "snapshot": _frame_to_b64(annotated_frame),
        "totalObservedPeople": max(1, total_people),
        "detections": detections,
    }
    def _post():
        try:
            r = _api.post(API_BASE_URL + "/api/violations", json=body, timeout=15)
            if r.status_code in (200, 201, 204):
                log.info("[API] Violation sent — %d detections", len(detections))
            else:
                log.warning("[API] HTTP %d: %s", r.status_code, r.text[:200])
        except Exception as e:
            log.warning("[API] %s", e)
    threading.Thread(target=_post, daemon=True).start()

VIOLATIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "violations")
os.makedirs(VIOLATIONS_DIR, exist_ok=True)

def save_violation_image(annotated_frame, cam_name, detections):
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    tags = "_".join(sorted({d["type"] for d in detections}))
    name = f"{cam_name}_{ts}_{tags}.jpg"
    path = os.path.join(VIOLATIONS_DIR, name)
    cv2.imwrite(path, annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    log.info("[SAVE] %s", path)

# ── MJPEG stream server ────────────────────────────────────────────────────────
_mjpeg_frames: dict[str, bytes] = {}   # cam_name -> latest JPEG bytes
_mjpeg_lock   = threading.Lock()

def _mjpeg_update(cam_name: str, frame):
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    if ok:
        with _mjpeg_lock:
            _mjpeg_frames[cam_name] = buf.tobytes()

class _MJPEGHandler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass   # silence access logs
    def do_GET(self):
        cam = self.path.lstrip("/")
        if not cam:
            # index page — wait up to 8s for at least one camera to appear
            for _ in range(16):
                with _mjpeg_lock:
                    names = list(_mjpeg_frames.keys())
                if names:
                    break
                time.sleep(0.5)
            body = "<html><head><meta http-equiv='refresh' content='3'></head><body><h3>Live Streams</h3><ul>" + \
                   "".join(f'<li><a href="/{n}">{n}</a></li>' for n in names) + \
                   ("" if names else "<li>No streams yet — refreshing...</li>") + \
                   "</ul></body></html>"
            self.send_response(200); self.send_header("Content-Type","text/html")
            self.end_headers(); self.wfile.write(body.encode()); return
        # specific cam — wait up to 8s for first frame before giving up
        for _ in range(16):
            with _mjpeg_lock:
                ready = cam in _mjpeg_frames
            if ready:
                break
            time.sleep(0.5)
        if cam not in _mjpeg_frames:
            self.send_response(404); self.end_headers()
            self.wfile.write(f"Camera '{cam}' not found or not yet streaming.".encode())
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with _mjpeg_lock:
                    data = _mjpeg_frames.get(cam)
                if data:
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                    )
                time.sleep(0.04)   # ~25 fps cap
        except (BrokenPipeError, ConnectionResetError):
            pass

def start_mjpeg_server(port: int = 8080):
    srv = ThreadingHTTPServer(("0.0.0.0", port), _MJPEGHandler)
    t   = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    log.info("[MJPEG] Streaming at http://0.0.0.0:%d/<cam-name>", port)

def api_send_heartbeat(cam_metrics):
    if API_TOKEN == "paste-your-jwt-here":
        return
    body = {
        "jetsonHeartbeat": {"host": platform.node(), "uptimeSec": _uptime()},
        "cameraHeartbeats": cam_metrics,
    }
    def _p():
        try:
            _api.post(API_BASE_URL + "/api/edge/heartbeat", json=body, timeout=10)
        except Exception:
            pass
    threading.Thread(target=_p, daemon=True).start()

def _uptime():
    try:
        with open("/proc/uptime") as f:
            return int(float(f.read().split()[0]))
    except Exception:
        return 0


# ===============================================================
#  FRAME GRABBER
# ===============================================================

class FrameGrabber:
    def __init__(self, url, name):
        self.url, self.name = url, name
        self._frame, self._lock = None, threading.Lock()
        self._running, self.ok = False, False

    def start(self):
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        for _ in range(50):
            time.sleep(0.1)
            if self._frame is not None:
                self.ok = True
                log.info("[%s] Stream opened", self.name)
                return True
        log.error("[%s] No frames", self.name)
        return False

    def get_frame(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def stop(self):
        self._running = False

    def _loop(self):
        cap = None
        _fail_streak = 0
        while self._running:
            if cap is None or not cap.isOpened():
                if cap: cap.release()
                cap = cv2.VideoCapture(self.url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    _fail_streak += 1
                    # back off: 3s for first few failures, then 30s to reduce log spam
                    time.sleep(3 if _fail_streak <= 3 else 30)
                    continue
                _fail_streak = 0
            ret, f = cap.read()
            if ret:
                with self._lock: self._frame = f
            else:
                cap.release(); cap = None; time.sleep(1)
        if cap: cap.release()


# ===============================================================
#  MOBILENETV3 RE-ID
# ===============================================================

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


# ===============================================================
#  VIT HELMET CLASSIFIER  (TensorRT engine)
# ===============================================================

class HelmetClassifier:
    """Runs the ViT helmet .engine via TensorRT + torch CUDA tensors."""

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

        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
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
        inp = self.tf(img).unsqueeze(0).float().cuda()       # (1,3,224,224) fp32
        out = torch.zeros(1, 2, dtype=torch.float32, device="cuda")

        self._ctx.set_tensor_address("pixel_values", int(inp.data_ptr()))
        self._ctx.set_tensor_address("logits",       int(out.data_ptr()))
        self._ctx.execute_v2([int(inp.data_ptr()), int(out.data_ptr())])

        p = torch.softmax(out.float()[0], dim=0)
        i = int(p.argmax())
        return self._LABELS[i], float(p[i])


# ===============================================================
#  HYBRID TRACKER
# ===============================================================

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


# ===============================================================
#  PAN DETECTOR
# ===============================================================

class PanDetector:
    def __init__(self):
        self.prev=None; self.pre_pan=None; self.panning=False; self.trig=0; self.stab=0

    def update(self, frame):
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160,120))
        if self.prev is None:
            self.prev=g; self.pre_pan=g; return "tracking"
        diff = np.mean(np.abs(g.astype(float)-self.prev.astype(float)))
        st = "tracking"
        if diff > PAN_THRESHOLD:
            self.trig += 1
            if self.trig >= PAN_CONSECUTIVE and not self.panning:
                self.panning=True; self.stab=0
            st = "panning" if self.panning else "tracking"
        else:
            self.trig = 0
            if not self.panning:
                self.pre_pan = g
            else:
                self.stab += 1
                if self.stab >= PAN_STOP_FRAMES:
                    self.panning = False
                    sd = np.mean(np.abs(g.astype(float)-self.pre_pan.astype(float))) if self.pre_pan is not None else 999
                    st = "pan_new" if sd > SCENE_CHANGE_THRESH else "pan_same"
                    self.pre_pan = g
                else:
                    st = "panning"
        self.prev = g
        return st


# ===============================================================
#  SPEAKER (queue <= 1)
# ===============================================================

class SpeakerManager:
    """
    Per-camera speaker. Queue depth <= 1.
    Multiple violations: play sequentially in priority order (CRANE first, then HELMET, repeat).
    One speaker mapped per camera. Cameras without mapping = silent.
    """

    def __init__(self):
        self._cam_state = {}   # cam_name -> {"violations": set(), "playing": bool, "stop": bool}
        self._lock = threading.Lock()

    def set_violations(self, cam_name, violation_types):
        """Update active violations for a camera. Pass empty set to clear."""
        ip = ESP32_CAMERA_MAP.get(cam_name)
        if not ip:
            return  # no speaker for this camera

        with self._lock:
            prev = self._cam_state.get(cam_name)

            if not violation_types:
                # No violations — stop after current clip finishes
                if prev:
                    prev["violations"] = set()
                    prev["stop"] = True
                return

            if prev and prev["playing"]:
                # Already playing — just update the violation set
                prev["violations"] = set(violation_types)
                prev["stop"] = False
                return

            # Start playing
            self._cam_state[cam_name] = {
                "violations": set(violation_types),
                "playing": True,
                "stop": False,
            }

        # Launch play loop in background
        threading.Thread(target=self._play_loop, args=(cam_name, ip), daemon=True).start()

    def _play_loop(self, cam_name, ip):
        """Plays violations sequentially, repeats while active. Queue depth <= 1."""
        while True:
            with self._lock:
                state = self._cam_state.get(cam_name)
                if not state or state["stop"] or not state["violations"]:
                    # No more violations — stop
                    if state:
                        state["playing"] = False
                    return

                # Sort by priority (highest first)
                active = sorted(
                    state["violations"],
                    key=lambda v: SOUND_PRIORITY.index(v) if v in SOUND_PRIORITY else -1,
                    reverse=True,
                )

            # Play each violation clip once, in priority order
            for vtype in active:
                # Check if we should stop before each clip
                with self._lock:
                    state = self._cam_state.get(cam_name)
                    if not state or state["stop"] or not state["violations"]:
                        if state:
                            state["playing"] = False
                        return

                cmd = SOUND_MAP.get(vtype)
                if not cmd:
                    continue

                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                        s.settimeout(5)
                        s.connect((ip, ESP32_PORT))
                        s.sendall((cmd + "\n").encode())
                        s.recv(1024)  # ESP32 acks immediately; sleep below waits for clip
                    log.info("[SPEAKER] %s played %s", cam_name, cmd)
                except Exception as e:
                    log.warning("[SPEAKER] %s %s FAILED: %s", cam_name, cmd, e)
                time.sleep(ALERT_CLIP_DURATION)  # pace loop to clip length before next play

            # Loop back — will check if violations still active

    def clear(self, cam_name):
        """Stop all alerts for this camera."""
        with self._lock:
            state = self._cam_state.get(cam_name)
            if state:
                state["violations"] = set()
                state["stop"] = True

# ===============================================================
#  HELPERS
# ===============================================================

def _person_at_height(bbox, ladder_boxes):
    """
    Returns True if person is at elevation via two checks:
    1. Elevation ratio: foot_y / bbox_height < threshold (person's feet are
       high in frame relative to their size — scale-invariant)
    2. Ladder overlap: person's feet (y2) are above the top 50% of any
       ladder bbox whose horizontal extent overlaps the person
    """
    x1, y1, x2, y2 = bbox
    bbox_h = y2 - y1

    # Ratio check (ignore tiny/distant detections)
    if bbox_h >= MIN_BODY_HEIGHT_FOR_CHECK:
        if (y2 / bbox_h) < ELEVATION_RATIO_THRESHOLD:
            return True

    # On-ladder check: foot above midpoint of any horizontally-overlapping ladder
    for (lx1, ly1, lx2, ly2, _) in ladder_boxes:
        if x2 < lx1 or x1 > lx2:           # no horizontal overlap
            continue
        if y2 < (ly1 + ly2) / 2:            # foot above ladder midpoint
            return True

    return False


def valid_person(b):
    w=b[2]-b[0]; h=b[3]-b[1]
    if h<MIN_CROP_HEIGHT or w<MIN_CROP_WIDTH: return False
    a=h/(w+1e-6)
    return MIN_ASPECT_RATIO<=a<=MAX_ASPECT_RATIO

def edge_den(crop):
    e=cv2.Canny(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),50,150)
    return np.count_nonzero(e)/(e.shape[0]*e.shape[1]+1e-6)

def annotate(frame, tracks, vstate, vehicles, ladders=None):
    out = frame.copy()
    for (vc,vx1,vy1,vx2,vy2) in vehicles:
        m=SAFETY_MARGIN
        cv2.rectangle(out,(vx1-m,vy1-m),(vx2+m,vy2+m),(0,255,180),1)
        cv2.rectangle(out,(vx1,vy1),(vx2,vy2),(0,200,255),2)
    for (lx1,ly1,lx2,ly2,lconf) in (ladders or []):
        cv2.rectangle(out,(lx1,ly1),(lx2,ly2),(0,255,255),2)
        label=f"Ladder {lconf:.0%}"
        (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
        cv2.rectangle(out,(lx1,ly1-th-8),(lx1+tw+6,ly1),(0,255,255),-1)
        cv2.putText(out,label,(lx1+3,ly1-4),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1,cv2.LINE_AA)
    for (tid,_,bbox) in tracks:
        x1,y1,x2,y2=bbox; vs=vstate.get(tid,{})
        h=vs.get("helmet","?"); cr=vs.get("crane",False); ah=vs.get("at_height",False)
        col=(0,0,255) if h=="no_helmet" or cr or ah else (0,200,0) if h=="helmet" else (255,255,0)
        cv2.rectangle(out,(x1,y1),(x2,y2),col,2)
        parts=["ID:%d"%tid]
        if h=="no_helmet": parts.append("NO HELMET")
        elif h=="helmet": parts.append("helmet")
        if cr: parts.append("DANGER")
        if ah: parts.append("AT HEIGHT")
        lb=" | ".join(parts)
        (tw,th),_=cv2.getTextSize(lb,cv2.FONT_HERSHEY_SIMPLEX,0.45,1)
        cv2.rectangle(out,(x1,y1-th-6),(x1+tw+4,y1),col,-1)
        cv2.putText(out,lb,(x1+2,y1-3),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1)
    return out


# ===============================================================
#  PER-CAMERA STATE
# ===============================================================

class CamState:
    def __init__(self, cid, name):
        self.cam_id, self.cam_name = cid, name
        self.tracker = HybridTracker()
        self.pan = PanDetector()
        self.vstate = {}    # tid -> {helmet, crane, sent_key}
        self.ladder_active = False
        self.has_people = False
        self.skip_ctr = 0
        self.frame_count = 0
        self.violations_sent = 0
        self._ft = time.time(); self._fn = 0; self.fps = 0.0

    def tick_fps(self):
        self._fn += 1
        if self._fn >= 10:
            self.fps = self._fn/max(time.time()-self._ft, 0.001)
            self._ft = time.time(); self._fn = 0


# ===============================================================
#  MAIN ENGINE
# ===============================================================

def run(cam_configs, display=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s", device)

    yolo = YOLO(YOLO_MODEL_PATH)
    ladder_yolo = YOLO(LADDER_MODEL_PATH)
    fe = FeatureExtractor(device)
    hc = HelmetClassifier(device)
    spk = SpeakerManager()

    grabbers, states = [], []
    for c in cam_configs:
        g = FrameGrabber(c["url"], c["name"]); g.start(); grabbers.append(g)
        cid = CAMERA_IDS[c["id_idx"]] if c["id_idx"]<len(CAMERA_IDS) else "cam-%d"%c["id_idx"]
        states.append(CamState(cid, c["name"]))

    log.info("Pipeline: %d cameras | display=%s", len(cam_configs), display)

    ci, pc, lhb = 0, 0, 0

    try:
        while True:
            c = cam_configs[ci]; g = grabbers[ci]; s = states[ci]
            ci = (ci+1) % len(cam_configs)

            frame = g.get_frame()
            if frame is None: continue
            s.frame_count += 1; s.tick_fps()

            # Adaptive FPS: skip 2/3 cycles when people present
            if s.has_people:
                s.skip_ctr += 1
                if s.skip_ctr < 3: continue
                s.skip_ctr = 0

            pc += 1; H, W = frame.shape[:2]

            # Pan
            ps = s.pan.update(frame)
            if ps == "panning": continue
            if ps == "pan_new":
                s.tracker.tracks.clear(); s.vstate.clear(); spk.clear(s.cam_name)
                log.info("[%s] New scene — wiped tracks", s.cam_name)
            elif ps == "pan_same":
                for t in s.tracker.tracks: s.tracker.tracks[t]["age"]=0

            # YOLO
            res = yolo(frame, conf=min(PERSON_CONF, VEHICLE_CONF), verbose=False)
            bboxes, vehicles = [], []
            if res[0].boxes is not None:
                for box in res[0].boxes:
                    cls=int(box.cls[0]); x1,y1,x2,y2=map(int,box.xyxy[0])
                    x1,y1=max(0,x1),max(0,y1); x2,y2=min(W,x2),min(H,y2)
                    cf=float(box.conf[0])
                    if cls==PERSON_CLASS and cf>=PERSON_CONF:
                        bx1=max(0,x1-BBOX_PAD_X); bx2=min(W,x2+BBOX_PAD_X)
                        b=(bx1,y1,bx2,y2)
                        if valid_person(b):
                            cr=frame[y1:y2,bx1:bx2]
                            if cr.size>0 and edge_den(cr)>=MIN_EDGE_DENSITY:
                                bboxes.append(b)
                    elif cls in VEHICLE_CLASSES and cf>=VEHICLE_CONF:
                        vehicles.append((cls,x1,y1,x2,y2))

            s.has_people = len(bboxes) > 0

            # Ladder detection
            ladder_boxes = []
            frame_area = H * W
            l_res = ladder_yolo(frame, conf=LADDER_CONF, classes=[LADDER_CLASS], verbose=False)
            if l_res[0].boxes is not None:
                for box in l_res[0].boxes:
                    lconf = float(box.conf[0])
                    lx1,ly1,lx2,ly2 = box.xyxy[0].tolist()
                    if (lx2-lx1)*(ly2-ly1)/frame_area > LADDER_MAX_AREA_FRAC:
                        continue
                    ladder_boxes.append((int(lx1),int(ly1),int(lx2),int(ly2),lconf))

            prev_ladder = s.ladder_active
            s.ladder_active = len(ladder_boxes) > 0
            if s.ladder_active and not prev_ladder:
                log.info("[%s] Ladder detected (%d box(es))", s.cam_name, len(ladder_boxes))
            elif not s.ladder_active and prev_ladder:
                spk.clear(s.cam_name)

            if not bboxes:
                s.tracker.update([],[],pc)
                gone = set(s.vstate.keys()) - set(s.tracker.tracks.keys())
                for t in gone: s.vstate.pop(t, None)
                # No people detected → no active violations → stop speaker immediately
                spk.set_violations(s.cam_name, set())
                ann_l = annotate(frame, [], {}, vehicles, ladder_boxes)
                hud="%s|FPS:%.1f|P:0|V:%d|L:%d"%(s.cam_name,s.fps,len(vehicles),len(ladder_boxes))
                cv2.putText(ann_l,hud,(8,22),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)
                _mjpeg_update(s.cam_name, cv2.resize(ann_l,(640,480)))
                if display:
                    cv2.imshow(s.cam_name, cv2.resize(ann_l,(640,480)))
                    if cv2.waitKey(1) & 0xFF == ord('q'): break
                continue

            # Re-ID embeddings
            embs = [fe.extract(frame[b[1]:b[3],b[0]:b[2]]) for b in bboxes]

            # Track
            tr = s.tracker.update(embs, bboxes, pc)

            # Classify every person every cycle
            new_dets = []
            any_viol = False
            active_violations = set()
            for (tid, is_new, bbox) in tr:
                x1,y1,x2,y2 = bbox
                prev = s.vstate.get(tid, {"helmet":"unknown","crane":False,"at_height":False,"sent":"none"})

                # Helmet — skip if head likely outside frame or person too small/distant
                H_frame = frame.shape[0]
                head_visible = y1 >= HEAD_MARGIN and (y2 - y1) >= MIN_HELMET_CROP_H
                if not head_visible:
                    hl = prev.get("helmet", "unknown")
                    hconf = 0.0
                else:
                    hl, hconf = hc.classify(frame, x1, y1, x2, y2)
                    if hconf < HELMET_CONF_MIN:
                        hl = prev.get("helmet", "unknown")

                # Vehicle proximity
                zone = False; gx=(x1+x2)//2; gy=y2
                for (vc,vx1,vy1,vx2,vy2) in vehicles:
                    m=SAFETY_MARGIN
                    if vx1-m<=gx<=vx2+m and vy1-m<=gy<=vy2+m:
                        zone=True; break

                # Height detection silenced — unreliable, causes duplicate dashboard alerts
                at_height = False

                cur_key = "%s_%s_%s" % (hl, zone, at_height)
                prev_key = prev.get("sent","none")

                if cur_key != prev_key:
                    if hl == "no_helmet":
                        sev = "CRITICAL" if zone else "STANDARD"
                        new_dets.append({"type":"NO_HELMET","severity":sev,"boxId":tid})
                    if zone:
                        new_dets.append({"type":"CRANE","severity":"CRITICAL","boxId":tid})
                    if at_height:
                        new_dets.append({"type":"HEIGHT_HARNESS","severity":"STANDARD","boxId":tid})
                    log.info("[%s] ID:%d -> helmet=%s crane=%s height=%s", s.cam_name, tid, hl, zone, at_height)

                s.vstate[tid] = {"helmet":hl,"crane":zone,"at_height":at_height,"sent":cur_key}

                if hl == "no_helmet":
                    active_violations.add("NO_HELMET"); any_viol=True
                if zone:
                    active_violations.add("CRANE"); any_viol=True
                if at_height:
                    active_violations.add("HEIGHT_HARNESS"); any_viol=True

            if any_viol:
                spk.set_violations(s.cam_name, active_violations)
            else:
                spk.set_violations(s.cam_name, set())

            # Annotate + send
            ann = annotate(frame, tr, s.vstate, vehicles, ladder_boxes)
            if new_dets:
                api_send_violation(ann, s.cam_id, len(bboxes), new_dets)
                save_violation_image(ann, s.cam_name, new_dets)
                s.violations_sent += 1

            # Cleanup gone
            gone = set(s.vstate.keys()) - set(s.tracker.tracks.keys())
            for t in gone: s.vstate.pop(t,None)

            # MJPEG live stream — always push annotated frame
            hud = "%s|FPS:%.1f|P:%d|V:%d|L:%d" % (s.cam_name, s.fps, len(bboxes), len(vehicles), len(ladder_boxes))
            cv2.putText(ann, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            _mjpeg_update(s.cam_name, cv2.resize(ann, (640, 480)))

            # Display
            if display:
                cv2.imshow(s.cam_name, cv2.resize(ann,(640,480)))

            # Heartbeat
            now=time.time()
            if now-lhb>=HEARTBEAT_SEC:
                lhb=now
                api_send_heartbeat({s2.cam_id:{"fps":round(s2.fps,1),"persons":len(s2.tracker.tracks),"violations":s2.violations_sent} for s2 in states})

            if display and cv2.waitKey(1)&0xFF==ord('q'): break

    except KeyboardInterrupt:
        log.info("Stopping...")

    for g in grabbers: g.stop()
    if display: cv2.destroyAllWindows()

    for s in states:
        log.info("[%s] frames=%d fps=%.1f violations=%d", s.cam_name, s.frame_count, s.fps, s.violations_sent)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--multiply", type=int, default=1)
    p.add_argument("--display", action="store_true")
    a = p.parse_args()

    cams = []
    for cam in CAMERAS:
        for i in range(a.multiply):
            sfx = "" if a.multiply==1 else "-%d"%(i+1)
            cams.append({"id_idx":cam["id_idx"],"url":cam["url"],"name":cam["name"]+sfx})

    log.info("%d real x%d = %d streams", len(CAMERAS), a.multiply, len(cams))
    start_mjpeg_server(port=8080)
    run(cams, a.display)
