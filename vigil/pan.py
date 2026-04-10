"""Pan / scene-change detector for PTZ cameras."""
import time
import cv2
import numpy as np

from .config import PAN_THRESHOLD, PAN_CONSECUTIVE, PAN_STOP_FRAMES, SCENE_CHANGE_THRESH


class PanDetector:
    def __init__(self):
        self.prev     = None
        self.pre_pan  = None
        self.panning  = False
        self.trig     = 0
        self.stab     = 0

    def update(self, frame) -> str:
        """
        Returns one of:
          "tracking"  — normal operation
          "panning"   — camera is moving, skip inference
          "pan_same"  — pan ended, same scene (reset track ages)
          "pan_new"   — pan ended, new scene (wipe tracks)
        """
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120))

        if self.prev is None:
            self.prev    = g
            self.pre_pan = g
            return "tracking"

        diff = np.mean(np.abs(g.astype(float) - self.prev.astype(float)))
        st   = "tracking"

        if diff > PAN_THRESHOLD:
            self.trig += 1
            if self.trig >= PAN_CONSECUTIVE and not self.panning:
                self.panning = True
                self.stab    = 0
            st = "panning" if self.panning else "tracking"
        else:
            self.trig = 0
            if not self.panning:
                self.pre_pan = g
            else:
                self.stab += 1
                if self.stab >= PAN_STOP_FRAMES:
                    self.panning = False
                    sd = (np.mean(np.abs(g.astype(float) - self.pre_pan.astype(float)))
                          if self.pre_pan is not None else 999)
                    st = "pan_new" if sd > SCENE_CHANGE_THRESH else "pan_same"
                    self.pre_pan = g
                else:
                    st = "panning"

        self.prev = g
        return st


class PtzTimer:
    """Timer-based PTZ scene controller — drop-in replacement for PanDetector
    when the camera follows a fixed dwell/pan cycle.

    Set per-camera in CAMERAS config:
        {"id_idx": 0, "url": "...", "name": "Cam-PTZ",
         "ptz": {"dwell": 15, "pan": 3}}

    Return values match PanDetector's API (pipeline.py checks the same strings):
        "tracking"  — dwelling normally, inference runs
        "panning"   — camera in transit, skip inference
        "pan_new"   — first call after arriving at new scene (wipe tracks once)

    To switch back to pixel-diff pan detection: remove the "ptz" key from the
    camera's entry in CAMERAS — pipeline.py will instantiate PanDetector instead.
    """

    def __init__(self, dwell: float, pan: float):
        self.dwell      = dwell   # seconds at each position
        self.pan        = pan     # seconds in transit
        self._t0        = time.time()
        self._panning   = False   # False = dwelling, True = in transit
        self._new_scene = False   # True for exactly one update() call after arriving

    def update(self, _frame=None) -> str:
        # Announce new scene exactly once after each arrival
        if self._new_scene:
            self._new_scene = False
            return "pan_new"

        elapsed = time.time() - self._t0
        if not self._panning:
            if elapsed >= self.dwell:
                self._panning = True
                self._t0      = time.time()
            return "tracking"
        else:
            if elapsed >= self.pan:
                self._panning   = False
                self._new_scene = True
                self._t0        = time.time()
            return "panning"
