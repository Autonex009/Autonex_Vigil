import cv2
import numpy as np

from config import PAN_THRESHOLD, PAN_CONSECUTIVE, PAN_STOP_FRAMES, SCENE_CHANGE_THRESH


class PanDetector:
    """Detects PTZ camera panning and scene changes via frame-diff."""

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
