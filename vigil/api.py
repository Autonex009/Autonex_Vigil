"""Dashboard API client — violations, heartbeat, snapshots."""
from __future__ import annotations
import base64
import logging
import os
import platform
import threading
import time
from datetime import datetime, timezone

import cv2
import requests

from .config import (
    API_BASE_URL, API_TOKEN,
    SNAPSHOT_MAX_W, SNAPSHOT_QUALITY,
    VIOLATIONS_DIR,
)

log = logging.getLogger("pipeline")

_api = requests.Session()
_api.headers.update({
    "Authorization": f"Bearer {API_TOKEN}",
    "Content-Type":  "application/json",
    "User-Agent":    "JetsonEdgeClient/1.0",
    "Accept":        "application/json",
})

os.makedirs(VIOLATIONS_DIR, exist_ok=True)


# ── helpers ────────────────────────────────────────────────────────────────────

def _frame_to_b64(frame) -> str:
    h, w = frame.shape[:2]
    if w > SNAPSHOT_MAX_W:
        s     = SNAPSHOT_MAX_W / w
        frame = cv2.resize(frame, (SNAPSHOT_MAX_W, int(h * s)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, SNAPSHOT_QUALITY])
    return base64.b64encode(buf).decode("utf-8") if ok else ""


def _uptime() -> int:
    try:
        with open("/proc/uptime") as f:
            return int(float(f.read().split()[0]))
    except Exception:
        return 0


# ── violations ─────────────────────────────────────────────────────────────────

def send_violation(annotated_frame, camera_id: str, total_people: int, detections: list):
    """
    POST /api/violations (async, fire-and-forget thread).

    201 = saved.
    204 = silently dropped by server (maintenance / outside shift / lunch window) — logged.
    429 = rate limited — retried once after Retry-After seconds.
    """
    if not detections or API_TOKEN == "paste-your-jwt-here":
        return

    body = {
        "cameraId":           camera_id,
        "occurredAt":         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "snapshot":           _frame_to_b64(annotated_frame),
        "totalObservedPeople": max(1, total_people),
        "detections":         detections,
    }

    def _post():
        for attempt in range(2):
            try:
                r = _api.post(API_BASE_URL + "/api/violations", json=body, timeout=15)
                if r.status_code == 201:
                    log.info("[API] Violation saved — %d detection(s)", len(detections))
                    return
                elif r.status_code == 204:
                    log.info("[API] Violation dropped by server (maintenance/shift/lunch)")
                    return
                elif r.status_code == 429 and attempt == 0:
                    retry_after = int(r.headers.get("Retry-After", r.json().get("retryAfter", 10)))
                    log.warning("[API] Rate limited — retrying in %ds", retry_after)
                    time.sleep(retry_after)
                else:
                    log.warning("[API] HTTP %d: %s", r.status_code, r.text[:200])
                    return
            except Exception as e:
                log.warning("[API] %s", e)
                return

    threading.Thread(target=_post, daemon=True).start()


def save_violation_image(annotated_frame, cam_name: str, detections: list):
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    tags = "_".join(sorted({d["type"] for d in detections}))
    name = f"{cam_name}_{ts}_{tags}.jpg"
    path = os.path.join(VIOLATIONS_DIR, name)
    cv2.imwrite(path, annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    log.info("[SAVE] %s", path)


# ── heartbeat ──────────────────────────────────────────────────────────────────

def send_heartbeat(cam_metrics: dict):
    """
    POST /api/edge/heartbeat (async).
    cam_metrics: {camera_id: {"fps": float, "inferenceMs": {"p50": int, "p99": int}}}
    """
    if API_TOKEN == "paste-your-jwt-here":
        return

    body = {
        "jetsonHeartbeat": {
            "host":      platform.node(),
            "uptimeSec": _uptime(),
        },
        "cameraHeartbeats": cam_metrics,
    }

    def _p():
        try:
            _api.post(API_BASE_URL + "/api/edge/heartbeat", json=body, timeout=10)
        except Exception:
            pass

    threading.Thread(target=_p, daemon=True).start()


# ── snapshots (zone intrusion reference) ───────────────────────────────────────

def send_snapshots(snapshots: list):
    """
    POST /api/config/cameras/snapshots
    snapshots: [{"cameraId": ..., "views": [{"ordinal": 1, "snapshot": "<b64>"}]}]
    """
    if API_TOKEN == "paste-your-jwt-here":
        return

    def _p():
        try:
            r = _api.post(API_BASE_URL + "/api/config/cameras/snapshots",
                          json={"snapshots": snapshots}, timeout=15)
            if r.status_code == 200:
                log.info("[API] Snapshots uploaded for %d camera(s)", len(snapshots))
            else:
                log.warning("[API] Snapshot upload HTTP %d: %s", r.status_code, r.text[:200])
        except Exception as e:
            log.warning("[API] Snapshot upload failed: %s", e)

    threading.Thread(target=_p, daemon=True).start()
