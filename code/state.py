import time

from tracker import HybridTracker
from pan import PanDetector


class CamState:
    """Holds all per-camera runtime state: tracker, pan detector, violation state, FPS."""

    def __init__(self, cam_id, cam_name):
        self.cam_id   = cam_id
        self.cam_name = cam_name
        self.tracker  = HybridTracker()
        self.pan      = PanDetector()
        self.vstate   = {}      # tid -> {helmet, crane, at_height, sent}
        self.ladder_active  = False
        self.has_people     = False
        self.skip_ctr       = 0
        self.frame_count    = 0
        self.violations_sent = 0
        self._ft = time.time(); self._fn = 0; self.fps = 0.0

    def tick_fps(self):
        self._fn += 1
        if self._fn >= 10:
            self.fps = self._fn / max(time.time() - self._ft, 0.001)
            self._ft = time.time(); self._fn = 0
