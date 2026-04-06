import base64
import glob
import platform
import shutil
import threading
import logging
from datetime import datetime, timezone

import cv2
import requests

from config import API_BASE_URL, API_TOKEN, SNAPSHOT_MAX_W, SNAPSHOT_QUALITY

log = logging.getLogger("pipeline")

_api = requests.Session()
_api.headers.update({
    "Authorization": "Bearer " + API_TOKEN,
    "Content-Type": "application/json",
    "User-Agent": "JetsonEdgeClient/1.0",
    "Accept": "application/json",
})


# ── Violations ─────────────────────────────────────────────────────────────────

def _frame_to_b64(frame):
    h, w = frame.shape[:2]
    if w > SNAPSHOT_MAX_W:
        s = SNAPSHOT_MAX_W / w
        frame = cv2.resize(frame, (SNAPSHOT_MAX_W, int(h * s)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, SNAPSHOT_QUALITY])
    return base64.b64encode(buf).decode("utf-8") if ok else ""


def send_violation(annotated_frame, camera_id, total_people, detections):
    """
    POST /api/violations
    detections: list of {"type", "severity", "boxId"} dicts.
    201 = saved. 204 = dropped (outside shift / lunch / maintenance).
    """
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
            if r.status_code == 201:
                log.info("[API] Violation saved — %d detection(s)", len(detections))
            elif r.status_code == 204:
                log.warning("[API] Violation dropped by server (shift/lunch/maintenance)")
            elif r.status_code == 429:
                retry = r.headers.get("Retry-After", "?")
                log.warning("[API] Rate limited — retry after %ss", retry)
            else:
                log.warning("[API] HTTP %d: %s", r.status_code, r.text[:200])
        except Exception as e:
            log.warning("[API] send_violation: %s", e)
    threading.Thread(target=_post, daemon=True).start()


# ── Heartbeat ──────────────────────────────────────────────────────────────────

def send_heartbeat(cam_metrics):
    """
    POST /api/edge/heartbeat
    cam_metrics: dict of cam_id -> {fps, persons, violations}
    Adds thermalC and disks from Jetson sysfs automatically.
    """
    if API_TOKEN == "paste-your-jwt-here":
        return

    jetson_hb = {
        "host":      platform.node(),
        "uptimeSec": _uptime(),
        "disks":     _disk_usage(),
    }
    thermal = _thermal_c()
    if thermal:
        jetson_hb["thermalC"] = thermal

    body = {
        "jetsonHeartbeat":  jetson_hb,
        "cameraHeartbeats": cam_metrics,
    }
    def _p():
        try:
            _api.post(API_BASE_URL + "/api/edge/heartbeat", json=body, timeout=10)
        except Exception:
            pass
    threading.Thread(target=_p, daemon=True).start()


# ── System helpers ─────────────────────────────────────────────────────────────

def _uptime():
    try:
        with open("/proc/uptime") as f:
            return int(float(f.read().split()[0]))
    except Exception:
        return 0


def _thermal_c():
    """Read CPU/GPU temps from Jetson thermal zones."""
    result = {}
    try:
        for zone_dir in glob.glob("/sys/devices/virtual/thermal/thermal_zone*/"):
            try:
                with open(zone_dir + "type") as f:
                    name = f.read().strip().lower()
                with open(zone_dir + "temp") as f:
                    temp = round(int(f.read().strip()) / 1000.0, 1)
                if "cpu" in name and "cpu" not in result:
                    result["cpu"] = temp
                elif "gpu" in name and "gpu" not in result:
                    result["gpu"] = temp
            except Exception:
                continue
    except Exception:
        pass
    return result if result else None


def _disk_usage():
    """Return disk usage for / (and /data if mounted)."""
    disks = []
    for mount in ("/", "/data"):
        try:
            u = shutil.disk_usage(mount)
            disks.append({"mount": mount, "usePct": round(u.used / u.total * 100)})
        except Exception:
            pass
    return disks
