#!/usr/bin/env python3
"""
Multi-Camera Safety Pipeline
=============================
Usage:
  python3 main.py                    # all cameras
  python3 main.py --display          # with preview window
  python3 main.py --multiply 3       # stress-test (3x streams)
"""

from __future__ import annotations

import argparse
import logging
import time

import cv2
import torch
from ultralytics import YOLO

import config
from api           import send_violation, send_heartbeat
from config_poller import CameraConfigPoller
from grabber       import FrameGrabber
from tracker       import FeatureExtractor
from detector      import HelmetClassifier
from speaker       import SpeakerManager
from vision        import valid_person, edge_den, person_at_height, annotate
from state         import CamState

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("pipeline")


def run(cam_configs, display=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s", device)

    yolo        = YOLO(config.YOLO_MODEL_PATH)
    ladder_yolo = YOLO(config.LADDER_MODEL_PATH)
    fe          = FeatureExtractor(device)
    hc          = HelmetClassifier(device)
    spk         = SpeakerManager()
    cfg_poller  = CameraConfigPoller()
    cfg_poller.start()   # blocks once for initial fetch, then polls in background

    grabbers, states = [], []
    for c in cam_configs:
        g = FrameGrabber(c["url"], c["name"])
        g.start()
        grabbers.append(g)
        cid = config.CAMERA_IDS[c["id_idx"]] if c["id_idx"] < len(config.CAMERA_IDS) else "cam-%d" % c["id_idx"]
        states.append(CamState(cid, c["name"]))

    log.info("Pipeline: %d cameras | display=%s", len(cam_configs), display)

    ci, pc, lhb = 0, 0, 0

    try:
        while True:
            c = cam_configs[ci]; g = grabbers[ci]; s = states[ci]
            ci = (ci + 1) % len(cam_configs)

            frame = g.get_frame()
            if frame is None: continue
            s.frame_count += 1; s.tick_fps()

            # Adaptive FPS: skip 2/3 cycles when people are present
            if s.has_people:
                s.skip_ctr += 1
                if s.skip_ctr < 3: continue
                s.skip_ctr = 0

            pc += 1; H, W = frame.shape[:2]

            # ── Pan detection ──────────────────────────────────────────────────
            ps = s.pan.update(frame)
            if ps == "panning": continue
            if ps == "pan_new":
                s.tracker.tracks.clear(); s.vstate.clear(); spk.clear(s.cam_name)
                log.info("[%s] New scene — wiped tracks", s.cam_name)
            elif ps == "pan_same":
                for t in s.tracker.tracks: s.tracker.tracks[t]["age"] = 0

            # ── Person + vehicle detection (yolov8m) ───────────────────────────
            res = yolo(frame, conf=min(config.PERSON_CONF, config.VEHICLE_CONF), verbose=False)
            bboxes, vehicles = [], []
            if res[0].boxes is not None:
                for box in res[0].boxes:
                    cls=int(box.cls[0]); x1,y1,x2,y2=map(int,box.xyxy[0])
                    x1,y1=max(0,x1),max(0,y1); x2,y2=min(W,x2),min(H,y2)
                    cf=float(box.conf[0])
                    if cls == config.PERSON_CLASS and cf >= config.PERSON_CONF:
                        bx1=max(0,x1-config.BBOX_PAD_X); bx2=min(W,x2+config.BBOX_PAD_X)
                        b=(bx1,y1,bx2,y2)
                        if valid_person(b):
                            cr=frame[y1:y2,bx1:bx2]
                            if cr.size > 0 and edge_den(cr) >= config.MIN_EDGE_DENSITY:
                                bboxes.append(b)
                    elif cls in config.VEHICLE_CLASSES and cf >= config.VEHICLE_CONF:
                        vehicles.append((cls,x1,y1,x2,y2))

            s.has_people = len(bboxes) > 0

            # ── Ladder detection (customyolobest) ──────────────────────────────
            ladder_boxes = []
            frame_area = H * W
            l_res = ladder_yolo(frame, conf=config.LADDER_CONF, classes=[config.LADDER_CLASS], verbose=False)
            if l_res[0].boxes is not None:
                for box in l_res[0].boxes:
                    lconf=float(box.conf[0])
                    lx1,ly1,lx2,ly2=box.xyxy[0].tolist()
                    if (lx2-lx1)*(ly2-ly1)/frame_area > config.LADDER_MAX_AREA_FRAC:
                        continue
                    ladder_boxes.append((int(lx1),int(ly1),int(lx2),int(ly2),lconf))

            prev_ladder = s.ladder_active
            s.ladder_active = len(ladder_boxes) > 0
            if s.ladder_active and not prev_ladder:
                log.info("[%s] Ladder detected (%d box(es))", s.cam_name, len(ladder_boxes))
            elif not s.ladder_active and prev_ladder:
                spk.clear(s.cam_name)

            # ── No people: cleanup + optional ladder display ───────────────────
            if not bboxes:
                s.tracker.update([], [], pc)
                gone = set(s.vstate.keys()) - set(s.tracker.tracks.keys())
                for t in gone: s.vstate.pop(t, None)
                if gone: spk.clear(s.cam_name)
                if display and ladder_boxes:
                    ann_l = annotate(frame, [], {}, vehicles, ladder_boxes)
                    hud = "%s|FPS:%.1f|P:0|V:%d|L:%d" % (s.cam_name, s.fps, len(vehicles), len(ladder_boxes))
                    cv2.putText(ann_l, hud, (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
                    cv2.imshow(s.cam_name, cv2.resize(ann_l, (640,480)))
                continue

            # ── Re-ID embeddings ───────────────────────────────────────────────
            embs = [fe.extract(frame[b[1]:b[3],b[0]:b[2]]) for b in bboxes]

            # ── Track ──────────────────────────────────────────────────────────
            tr = s.tracker.update(embs, bboxes, pc)

            # ── Per-camera detection config from dashboard ─────────────────────
            cam_cfg = cfg_poller.get(s.cam_id)

            # ── Per-person classify + violation detection ──────────────────────
            new_dets = []
            any_viol = False
            active_violations = set()

            for (tid, is_new, bbox) in tr:
                x1,y1,x2,y2 = bbox
                prev = s.vstate.get(tid, {"helmet":"unknown","crane":False,"at_height":False,"sent":"none"})

                # Helmet (TRT ViT) — only if enabled for this camera
                if cam_cfg["NO_HELMET"]:
                    hl, hconf = hc.classify(frame, x1, y1, x2, y2)
                    if hconf < config.HELMET_CONF_MIN:
                        hl = prev.get("helmet", "unknown")
                else:
                    hl = "unknown"

                # Vehicle proximity — only if CRANE enabled
                zone = False
                if cam_cfg["CRANE"]:
                    gx=(x1+x2)//2; gy=y2
                    for (vc,vx1,vy1,vx2,vy2) in vehicles:
                        m=config.SAFETY_MARGIN
                        if vx1-m<=gx<=vx2+m and vy1-m<=gy<=vy2+m:
                            zone=True; break

                # Height detection silenced (accuracy too low) — keep False to avoid
                # spurious re-triggers of other violations via cur_key changes
                at_height = False

                cur_key  = "%s_%s_%s" % (hl, zone, at_height)
                prev_key = prev.get("sent", "none")

                if cur_key != prev_key:
                    if hl == "no_helmet":
                        sev = "CRITICAL" if zone else "STANDARD"
                        new_dets.append({"type": "NO_HELMET", "severity": sev, "boxId": tid})
                    if zone:
                        new_dets.append({"type": "CRANE", "severity": "CRITICAL", "boxId": tid})
                    # HEIGHT_HARNESS dashboard reporting disabled
                    # if at_height:
                    #     new_dets.append({"type": "HEIGHT_HARNESS", "severity": "STANDARD", "boxId": tid})
                    log.info("[%s] ID:%d -> helmet=%s crane=%s height=%s", s.cam_name, tid, hl, zone, at_height)

                s.vstate[tid] = {"helmet":hl,"crane":zone,"at_height":at_height,"sent":cur_key}

                if hl == "no_helmet": active_violations.add("NO_HELMET");     any_viol=True
                if zone:              active_violations.add("CRANE");          any_viol=True
                # if at_height:         active_violations.add("HEIGHT_HARNESS"); any_viol=True

            spk.set_violations(s.cam_name, active_violations if any_viol else set())

            # ── Annotate + send to dashboard ───────────────────────────────────
            ann = annotate(frame, tr, s.vstate, vehicles, ladder_boxes)
            if new_dets:
                send_violation(ann, s.cam_id, len(bboxes), new_dets)
                s.violations_sent += 1

            # ── Cleanup gone tracks ────────────────────────────────────────────
            gone = set(s.vstate.keys()) - set(s.tracker.tracks.keys())
            for t in gone: s.vstate.pop(t, None)

            # ── Display ────────────────────────────────────────────────────────
            if display:
                hud = "%s|FPS:%.1f|P:%d|V:%d|L:%d" % (s.cam_name, s.fps, len(bboxes), len(vehicles), len(ladder_boxes))
                cv2.putText(ann, hud, (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
                cv2.imshow(s.cam_name, cv2.resize(ann, (640,480)))

            # ── Heartbeat ──────────────────────────────────────────────────────
            now = time.time()
            if now - lhb >= config.HEARTBEAT_SEC:
                lhb = now
                send_heartbeat({
                    s2.cam_id: {"fps": round(s2.fps, 1), "persons": len(s2.tracker.tracks), "violations": s2.violations_sent}
                    for s2 in states
                })


            if display and cv2.waitKey(1) & 0xFF == ord('q'):
                break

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
    for cam in config.CAMERAS:
        for i in range(a.multiply):
            sfx = "" if a.multiply == 1 else "-%d" % (i+1)
            cams.append({"id_idx": cam["id_idx"], "url": cam["url"], "name": cam["name"] + sfx})

    log.info("%d real x%d = %d streams", len(config.CAMERAS), a.multiply, len(cams))
    run(cams, a.display)
