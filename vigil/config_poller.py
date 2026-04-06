"""
Per-camera detection config poller.

Polls POST /api/config/cameras/config/batch every CONFIG_POLL_SEC seconds.

Response shape per camera:
  {
    "cameraId": "...",
    "version": 3,
    "detections": [
      {"type": "NO_HELMET",      "enabled": true},
      {"type": "HEIGHT_HARNESS", "enabled": true},
      {"type": "CRANE",          "enabled": false},
      {"type": "ZONE_INTRUSION", "enabled": true, "snapshotRequested": false, "views": [...]}
    ],
    "shifts": [
      {"shiftId": "...", "shiftStart": "06:00", "shiftEnd": "14:00",
       "lunchStart": "12:00", "lunchEnd": "13:00"}
    ],
    "assignedShiftIds": ["..."]
  }

null value for a camera = no config row yet → treat as all detections enabled.
"""
from __future__ import annotations
import logging
import threading
import time

import requests

from .config import API_BASE_URL, API_TOKEN, CONFIG_POLL_SEC

log = logging.getLogger("pipeline")

# Default when server returns null or fetch fails — enable everything
_DEFAULT = {
    "NO_HELMET":      True,
    "HEIGHT_HARNESS": True,
    "CRANE":          True,
    "ZONE_INTRUSION": False,   # off until boundary coords arrive
}

_api = requests.Session()
_api.headers.update({
    "Authorization": f"Bearer {API_TOKEN}",
    "Content-Type":  "application/json",
    "User-Agent":    "JetsonEdgeClient/1.0",
    "Accept":        "application/json",
})


class CameraConfigPoller:
    """
    Background thread that keeps per-camera detection config fresh.

    Usage:
        poller = CameraConfigPoller(camera_ids)
        poller.start()

        cfg = poller.get(camera_id)
        if cfg["NO_HELMET"]: ...

        # Zone intrusion — placeholder, not yet implemented
        zones = poller.get_zones(camera_id)   # list of polygon lists (normalized coords)
    """

    def __init__(self, camera_ids: list[str]):
        self._camera_ids      = camera_ids
        self._config:          dict[str, dict] = {}   # cam_id -> detection flags
        self._zones:           dict[str, list] = {}   # cam_id -> list of polygon point lists
        self._snap_requested:  dict[str, bool] = {}   # cam_id -> snapshot needed by dashboard
        self._lock = threading.Lock()

    def start(self):
        self._fetch()   # blocking fetch on startup so config is ready before first frame
        threading.Thread(target=self._loop, daemon=True).start()
        log.info("[Config] Poller started — interval=%ds, cameras=%d",
                 CONFIG_POLL_SEC, len(self._camera_ids))

    def get(self, cam_id: str) -> dict:
        """Return detection flags for a camera. Falls back to all-enabled defaults."""
        with self._lock:
            return dict(self._config.get(cam_id, _DEFAULT))

    def get_zones(self, cam_id: str) -> list:
        """
        Return zone intrusion polygon list for a camera.
        Each polygon is a list of {"x": float, "y": float} normalized points.
        Returns empty list when ZONE_INTRUSION is disabled or not configured.
        """
        with self._lock:
            return list(self._zones.get(cam_id, []))

    def pop_snapshot_request(self, cam_id: str) -> bool:
        """
        Returns True (and clears the flag) if the dashboard requested a snapshot
        for this camera since the last poll. Call once per processed frame.
        """
        with self._lock:
            if self._snap_requested.get(cam_id):
                self._snap_requested[cam_id] = False
                return True
            return False

    # ── internal ──────────────────────────────────────────────────────────────

    def _loop(self):
        while True:
            time.sleep(CONFIG_POLL_SEC)
            self._fetch()

    def _fetch(self):
        try:
            r = _api.post(
                API_BASE_URL + "/api/config/cameras/config/batch",
                json={"cameraIds": self._camera_ids},
                timeout=10,
            )
            if r.status_code != 200:
                log.warning("[Config] Batch fetch HTTP %d: %s", r.status_code, r.text[:200])
                return

            data               = r.json()   # cam_id -> config_obj | null
            new_config         = {}
            new_zones          = {}
            snap_requested_ids = set()

            for cam_id, cam_cfg in data.items():
                if cam_cfg is None:
                    new_config[cam_id] = dict(_DEFAULT)
                    new_zones[cam_id]  = []
                    continue

                flags = dict(_DEFAULT)
                zones = []

                for det in cam_cfg.get("detections", []):
                    dtype   = det.get("type")
                    enabled = bool(det.get("enabled", True))

                    if dtype in flags:
                        flags[dtype] = enabled

                    # Parse zone intrusion boundary coordinates (placeholder — not enforced yet)
                    if dtype == "ZONE_INTRUSION" and enabled:
                        for view in det.get("views", []):
                            for polygon in view.get("boundaryCoordinates", []):
                                if polygon:
                                    zones.append(polygon)

                        # Dashboard wants a fresh reference frame for zone drawing
                        if det.get("snapshotRequested"):
                            snap_requested_ids.add(cam_id)
                            log.info("[Config] snapshotRequested=true for cam %s", cam_id)

                new_config[cam_id] = flags
                new_zones[cam_id]  = zones

            with self._lock:
                self._config = new_config
                self._zones  = new_zones
                for cam_id in snap_requested_ids:
                    self._snap_requested[cam_id] = True

            log.info("[Config] Updated for %d camera(s)", len(new_config))

        except Exception as e:
            log.warning("[Config] Fetch failed: %s", e)
