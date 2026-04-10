"""
Per-camera detection loop.

run(cam_configs, display, mjpeg_port) is the target for each worker process.
Each process owns its own model instances — nothing is shared across processes.
"""
from __future__ import annotations
import logging
import os
import time
from collections import OrderedDict

import cv2
import torch
from ultralytics import YOLO

from .config import (
    YOLO_MODEL_PATH, LADDER_MODEL_PATH, POSE_MODEL_PATH,
    CAMERA_IDS,
    HEARTBEAT_SEC, SAFETY_MARGIN, PEOPLE_PROCESS_INTERVAL, NOPEOPLE_PROCESS_INTERVAL,
)
from .grabber      import FrameGrabber
from .tracker      import FeatureExtractor, HybridTracker
from .helmet       import HelmetClassifier
from .detector     import run_yolo, run_ladder, person_at_height, get_pose_results
from .pan          import PanDetector, PtzTimer
from .speaker      import SpeakerManager
from .annotate     import annotate
from .config_poller import CameraConfigPoller
from . import api, mjpeg

log = logging.getLogger("pipeline")


# ── per-camera state ──────────────────────────────────────────────────────────

class CamState:
    def __init__(self, cam_id: str, cam_name: str, single_view: bool = False, ptz: dict = None):
        self.cam_id      = cam_id
        self.cam_name    = cam_name
        self.single_view = single_view   # if True, snap_ordinal never increments
        self.tracker  = HybridTracker()
        # Switch: "ptz" key in camera config → fixed timer; absent → pixel-diff detector
        if ptz:
            self.pan = PtzTimer(dwell=ptz["dwell"], pan=ptz["pan"])
        else:
            self.pan = PanDetector()
        self.vstate: dict = {}   # tid -> {helmet, crane, at_height, sent}
        self.ladder_active   = False
        self.has_people      = False
        self.last_processed  = 0.0
        self.frame_count     = 0
        self.violations_sent = 0
        self.snap_ordinal    = 1   # increments each time camera pans to a new scene
        self.viol_clear_ctr  = 0   # consecutive frames with no violation before stopping speaker
        self.last_ann        = None  # last annotated frame — replayed during throttle for smooth demo
        self._ft = time.time(); self._fn = 0; self.fps = 0.0

    def tick_fps(self):
        self._fn += 1
        if self._fn >= 10:
            self.fps = self._fn / max(time.time() - self._ft, 0.001)
            self._ft = time.time(); self._fn = 0


# ── helpers ───────────────────────────────────────────────────────────────────

def _point_in_any_zone(px: int, py: int, W: int, H: int, zones: list) -> bool:
    """
    Ray-casting point-in-polygon check against a list of normalized polygons.
    px, py — pixel coords of the point to test (typically person's feet centre).
    zones  — list of polygons, each polygon = [{"x": float, "y": float}, ...] (0-1 range).
    """
    for polygon in zones:
        if len(polygon) < 3:
            continue
        pts    = [(p["x"] * W, p["y"] * H) for p in polygon]
        inside = False
        n      = len(pts)
        j      = n - 1
        for i in range(n):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if ((yi > py) != (yj > py)) and \
               (px < (xj - xi) * (py - yi) / (yj - yi + 1e-9) + xi):
                inside = not inside
            j = i
        if inside:
            return True
    return False


# ── main loop ─────────────────────────────────────────────────────────────────

def run(cam_configs: list[dict], display: bool = False, mjpeg_port: int = 8080):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("[Pipeline] Device: %s | cameras: %d | mjpeg_port: %d",
             device, len(cam_configs), mjpeg_port)

    # Models — each process loads its own copies
    yolo        = YOLO(YOLO_MODEL_PATH)
    ladder_yolo = YOLO(LADDER_MODEL_PATH)
    pose_yolo   = YOLO(POSE_MODEL_PATH) if POSE_MODEL_PATH and os.path.isfile(POSE_MODEL_PATH) else None
    if pose_yolo:
        log.info("[Pipeline] Pose model loaded: %s", POSE_MODEL_PATH)
    else:
        log.info("[Pipeline] No pose model — head visibility via geometry only")
    fe          = FeatureExtractor(device)
    hc          = HelmetClassifier(device)
    spk         = SpeakerManager()

    # Per-camera config poller
    cam_ids = [
        CAMERA_IDS[c["id_idx"]] if c["id_idx"] < len(CAMERA_IDS) else "cam-%d" % c["id_idx"]
        for c in cam_configs
    ]
    poller = CameraConfigPoller(cam_ids)
    poller.start()

    # Grabbers + state objects
    grabbers, states = [], []
    for c in cam_configs:
        g = FrameGrabber(c["url"], c["name"])
        g.start()
        grabbers.append(g)
        cid = CAMERA_IDS[c["id_idx"]] if c["id_idx"] < len(CAMERA_IDS) else "cam-%d" % c["id_idx"]
        states.append(CamState(cid, c["name"],
                               single_view=c.get("single_view", False),
                               ptz=c.get("ptz")))

    # MJPEG server for this process
    mjpeg.start(port=mjpeg_port)

    ci, pc, lhb = 0, 0, 0.0

    try:
        while True:
            c = cam_configs[ci]; g = grabbers[ci]; s = states[ci]
            ci = (ci + 1) % len(cam_configs)

            frame = g.get_frame()
            if frame is None:
                continue

            # Pan detection — MUST run on every grabbed frame at full FPS.
            # Running it only on throttled frames (every 3 s) caused false
            # pan triggers: a person walking in the zone creates a mean pixel
            # diff > PAN_THRESHOLD across a 3-second frame gap, locking the
            # pipeline in "panning" state and killing all detection.
            ps = s.pan.update(frame)
            if ps == "panning":
                mjpeg.update(s.cam_name, cv2.resize(frame, (640, 480)))
                if display:
                    cv2.imshow(s.cam_name, cv2.resize(frame, (640, 480)))
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        raise KeyboardInterrupt
                time.sleep(0.02)
                continue
            if ps == "pan_new":
                s.tracker.tracks.clear()
                s.vstate.clear()
                spk.clear(s.cam_name)
                if not s.single_view:
                    s.snap_ordinal += 1
                # Send new reference frame so officer can update zone for new scene
                cfg_now = poller.get(s.cam_id)
                if cfg_now.get("ZONE_INTRUSION"):
                    existing_zones = poller.get_zones(s.cam_id)
                    snap_frame = annotate(frame, [], {}, [], zones=existing_zones or None)
                    api.send_snapshots([{
                        "cameraId": s.cam_id,
                        "views": [{"ordinal": s.snap_ordinal,
                                   "snapshot": api._frame_to_b64(snap_frame)}],
                    }])
                    log.info("[%s] New scene snapshot sent (ordinal=%d)",
                             s.cam_name, s.snap_ordinal)
                log.info("[%s] New scene — wiped tracks", s.cam_name)
            elif ps == "pan_same":
                for t in s.tracker.tracks:
                    s.tracker.tracks[t]["age"] = 0

            s.frame_count += 1
            s.tick_fps()

            # Adaptive throttle
            #   people present : 1 inference per PEOPLE_PROCESS_INTERVAL   (3 s)
            #   scene empty    : 1 inference per NOPEOPLE_PROCESS_INTERVAL  (1 s)
            # Sleep for exactly the remaining time until next inference is due —
            # avoids spinning get_frame() repeatedly when there's nothing to do.
            now      = time.time()
            elapsed  = now - s.last_processed
            interval = PEOPLE_PROCESS_INTERVAL if s.has_people else NOPEOPLE_PROCESS_INTERVAL
            remaining = interval - elapsed
            if remaining > 0:
                if s.has_people:
                    disp = s.last_ann if s.last_ann is not None else cv2.resize(frame, (640, 480))
                    mjpeg.update(s.cam_name, disp)
                    if display:
                        cv2.imshow(s.cam_name, disp)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            raise KeyboardInterrupt
                time.sleep(remaining)
                continue
            s.last_processed = now

            pc += 1
            H, W = frame.shape[:2]

            # Per-camera detection config from dashboard
            cfg = poller.get(s.cam_id)

            # Snapshot request — dashboard wants current frame for zone drawing
            if poller.pop_snapshot_request(s.cam_id):
                existing_zones = poller.get_zones(s.cam_id)
                snap_frame = annotate(frame, [], {}, [], zones=existing_zones or None)
                api.send_snapshots([{
                    "cameraId": s.cam_id,
                    "views": [{"ordinal": s.snap_ordinal,
                               "snapshot": api._frame_to_b64(snap_frame)}],
                }])
                log.info("[%s] Snapshot sent (ordinal=%d, dashboard request)",
                         s.cam_name, s.snap_ordinal)

            # YOLO — person + vehicle detection
            bboxes, vehicles = run_yolo(yolo, frame)
            s.has_people = len(bboxes) > 0

            # Ladder detection
            ladder_boxes = run_ladder(ladder_yolo, frame)
            prev_ladder  = s.ladder_active
            s.ladder_active = len(ladder_boxes) > 0
            if s.ladder_active and not prev_ladder:
                log.info("[%s] Ladder detected (%d box(es))", s.cam_name, len(ladder_boxes))
            elif not s.ladder_active and prev_ladder:
                spk.clear(s.cam_name)

            # No people in frame
            if not bboxes:
                s.tracker.update([], [], pc)
                gone = set(s.vstate.keys()) - set(s.tracker.tracks.keys())
                for t in gone:
                    s.vstate.pop(t, None)
                spk.set_violations(s.cam_name, set())

                _zones = poller.get_zones(s.cam_id) if cfg.get("ZONE_INTRUSION") else None
                ann_l = annotate(frame, [], {}, vehicles, ladder_boxes, zones=_zones)
                hud   = "%s|FPS:%.1f|P:0|V:%d|L:%d" % (
                    s.cam_name, s.fps, len(vehicles), len(ladder_boxes))
                cv2.putText(ann_l, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                mjpeg.update(s.cam_name, cv2.resize(ann_l, (640, 480)))
                if display:
                    cv2.imshow(s.cam_name, cv2.resize(ann_l, (640, 480)))
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                continue

            # Re-ID embeddings
            embs = [fe.extract(frame[b[1]:b[3], b[0]:b[2]]) for b in bboxes]

            # Track update
            tr = s.tracker.update(embs, bboxes, pc)

            # Pose — run once, get head visibility + body keypoints for zone check
            head_vis_list, body_kpts_list = get_pose_results(pose_yolo, frame, bboxes)

            # Fetch zones once per frame (not per person)
            frame_zones = poller.get_zones(s.cam_id) if cfg["ZONE_INTRUSION"] else []

            # Per-person classification
            new_dets          = []
            any_viol          = False
            active_violations = set()

            for idx, (tid, is_new, bbox) in enumerate(tr):
                x1, y1, x2, y2 = bbox
                head_visible    = head_vis_list[idx] if idx < len(head_vis_list) else True
                prev = s.vstate.get(tid, {
                    "helmet": "unknown", "crane": False, "at_height": False,
                    "zone_intrusion": False,
                })

                # Zone intrusion — check if any body keypoint is inside a drawn polygon.
                # This is independent of other detections — helmet/crane/height always run.
                zone_intrusion = False
                if cfg["ZONE_INTRUSION"] and frame_zones:
                    kpts = body_kpts_list[idx] if idx < len(body_kpts_list) else []
                    if kpts:
                        zone_intrusion = any(
                            _point_in_any_zone(px, py, W, H, frame_zones)
                            for px, py in kpts
                        )
                    else:
                        # fallback: feet centre
                        zone_intrusion = _point_in_any_zone(
                            (x1 + x2) // 2, y2, W, H, frame_zones
                        )

                # Helmet classification (gated by per-camera config + geometric guards + pose)
                if cfg["NO_HELMET"]:
                    hl, hconf = hc.classify(frame, x1, y1, x2, y2,
                                            prev_label=prev.get("helmet", "unknown"),
                                            head_visible=head_visible)
                else:
                    hl, hconf = "unknown", 0.0

                # Vehicle proximity (CRANE)
                zone = False
                if cfg["CRANE"]:
                    gx, gy = (x1+x2)//2, y2
                    for (vc, vx1, vy1, vx2, vy2) in vehicles:
                        m = SAFETY_MARGIN
                        if vx1-m <= gx <= vx2+m and vy1-m <= gy <= vy2+m:
                            zone = True; break

                # Height detection — ladder overlap or person on top of vehicle
                at_height, height_src = False, "none"
                if cfg["HEIGHT_HARNESS"]:
                    kpts = body_kpts_list[idx] if idx < len(body_kpts_list) else []
                    at_height, height_src = person_at_height(bbox, ladder_boxes, vehicles, body_kpts=kpts)

                # Per-violation rising-edge detection → only send to dashboard when a
                # violation newly appears (False→True / non-violation→violation).
                # Previously a combined cur_key caused every fluctuation of any single
                # field (e.g. hl flickering "no_helmet"↔"unknown") to re-send ALL
                # currently active violations, flooding the dashboard.
                prev_helmet       = prev.get("helmet", "unknown")
                prev_crane        = prev.get("crane", False)
                prev_at_height    = prev.get("at_height", False)
                prev_zone         = prev.get("zone_intrusion", False)

                if hl == "no_helmet" and prev_helmet != "no_helmet":
                    sev = "CRITICAL" if zone else "STANDARD"
                    new_dets.append({"type": "NO_HELMET", "severity": sev, "boxId": tid})
                if hl == "no_helmet" and zone and not (prev_helmet == "no_helmet" and prev_crane):
                    new_dets.append({"type": "NO_HELMET_NEAR_CRANE", "severity": "CRITICAL", "boxId": tid})
                if zone and not prev_crane:
                    new_dets.append({"type": "CRANE", "severity": "CRITICAL", "boxId": tid})
                if at_height and not prev_at_height:
                    new_dets.append({"type": "HEIGHT_HARNESS", "severity": "STANDARD", "boxId": tid})
                if zone_intrusion and not prev_zone:
                    new_dets.append({"type": "ZONE_INTRUSION", "severity": "CRITICAL", "boxId": tid})

                if new_dets:
                    log.info("[%s] ID:%d → helmet=%s crane=%s height=%s[%s] zone=%s",
                             s.cam_name, tid, hl, zone, at_height, height_src, zone_intrusion)

                s.vstate[tid] = {"helmet": hl, "crane": zone, "at_height": at_height,
                                 "zone_intrusion": zone_intrusion}

                if hl == "no_helmet":
                    active_violations.add("NO_HELMET"); any_viol = True
                if hl == "no_helmet" and zone:
                    active_violations.add("NO_HELMET_NEAR_CRANE"); any_viol = True
                if zone:
                    active_violations.add("CRANE"); any_viol = True
                if at_height:
                    active_violations.add("HEIGHT_HARNESS"); any_viol = True
                if zone_intrusion:
                    active_violations.add("ZONE_INTRUSION"); any_viol = True

            # Speaker
            if any_viol:
                spk.set_violations(s.cam_name, active_violations)
            else:
                spk.set_violations(s.cam_name, set())

            # Annotate + send to dashboard
            ann = annotate(frame, tr, s.vstate, vehicles, ladder_boxes, zones=frame_zones or None)
            if new_dets:
                api.send_violation(ann, s.cam_id, len(bboxes), new_dets)
                api.save_violation_image(ann, s.cam_name, new_dets)
                s.violations_sent += 1

            # Cleanup expired tracks from vstate
            gone = set(s.vstate.keys()) - set(s.tracker.tracks.keys())
            for t in gone:
                s.vstate.pop(t, None)

            # MJPEG + display
            hud = "%s|FPS:%.1f|P:%d|V:%d|L:%d" % (
                s.cam_name, s.fps, len(bboxes), len(vehicles), len(ladder_boxes))
            cv2.putText(ann, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            s.last_ann = cv2.resize(ann, (640, 480))
            mjpeg.update(s.cam_name, s.last_ann)

            if display:
                cv2.imshow(s.cam_name, cv2.resize(ann, (640, 480)))

            # Heartbeat
            now = time.time()
            if now - lhb >= HEARTBEAT_SEC:
                lhb = now
                api.send_heartbeat({
                    s2.cam_id: {"fps": round(s2.fps, 1)}
                    for s2 in states
                })

            if display and cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        log.info("[Pipeline] Stopping...")

    for g in grabbers:
        g.stop()
    if display:
        cv2.destroyAllWindows()

    for s in states:
        log.info("[%s] frames=%d fps=%.1f violations=%d",
                 s.cam_name, s.frame_count, s.fps, s.violations_sent)
