"""
config_poller.py
================
Polls POST /api/config/cameras/config/batch every POLL_SEC seconds.

Response shape per camera:
  {
    "detections": [
      {"type": "NO_HELMET",      "enabled": true},
      {"type": "HEIGHT_HARNESS", "enabled": true},
      {"type": "CRANE",          "enabled": false},
      {"type": "ZONE_INTRUSION", "enabled": true, "views": [...]}
    ]
  }

null response for a camera id = no config saved yet → treat as all detections enabled.
"""

import threading
import time
import logging

import requests

from config import API_BASE_URL, API_TOKEN, CAMERA_IDS

log = logging.getLogger("pipeline")

POLL_SEC = 60   # how often to refresh config from dashboard

# Default when server returns null or fetch fails — enable everything
_DEFAULT_DETECTIONS = {
    "NO_HELMET":      True,
    "HEIGHT_HARNESS": True,
    "CRANE":          True,
    "ZONE_INTRUSION": False,  # off by default until boundary coords arrive
}

_api = requests.Session()
_api.headers.update({
    "Authorization": "Bearer " + API_TOKEN,
    "Content-Type": "application/json",
    "User-Agent": "JetsonEdgeClient/1.0",
    "Accept": "application/json",
})


class CameraConfigPoller:
    """
    Background thread that keeps per-camera detection config fresh.

    Usage:
        poller = CameraConfigPoller()
        poller.start()

        # in detection loop:
        cfg = poller.get(camera_id)
        if cfg["NO_HELMET"]: ...
    """

    def __init__(self):
        # cam_id -> {"NO_HELMET": bool, "HEIGHT_HARNESS": bool, "CRANE": bool, "ZONE_INTRUSION": bool}
        self._config: dict[str, dict] = {}
        self._lock = threading.Lock()

    def start(self):
        self._fetch()   # blocking fetch on startup so config is ready before first frame
        threading.Thread(target=self._loop, daemon=True).start()
        log.info("[Config] Poller started (interval=%ds)", POLL_SEC)

    def get(self, cam_id: str) -> dict:
        """Return detection flags for a camera. Falls back to defaults if unknown."""
        with self._lock:
            return dict(self._config.get(cam_id, _DEFAULT_DETECTIONS))

    # ── internal ──────────────────────────────────────────────────────────────

    def _loop(self):
        while True:
            time.sleep(POLL_SEC)
            self._fetch()

    def _fetch(self):
        try:
            r = _api.post(
                API_BASE_URL + "/api/config/cameras/config/batch",
                json={"cameraIds": CAMERA_IDS},
                timeout=10,
            )
            if r.status_code != 200:
                log.warning("[Config] Batch fetch HTTP %d: %s", r.status_code, r.text[:200])
                return

            data = r.json()   # dict: cam_id -> config_obj | null
            new_config = {}

            for cam_id, cam_cfg in data.items():
                if cam_cfg is None:
                    # Server has no row yet — use defaults (all enabled)
                    new_config[cam_id] = dict(_DEFAULT_DETECTIONS)
                    continue

                flags = dict(_DEFAULT_DETECTIONS)   # start from defaults
                for det in cam_cfg.get("detections", []):
                    dtype = det.get("type")
                    if dtype in flags:
                        flags[dtype] = bool(det.get("enabled", True))

                new_config[cam_id] = flags

            with self._lock:
                self._config = new_config

            log.info("[Config] Updated for %d camera(s)", len(new_config))

        except Exception as e:
            log.warning("[Config] Fetch failed: %s", e)
