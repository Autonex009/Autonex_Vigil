import threading
import time
import logging

import cv2

log = logging.getLogger("pipeline")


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
        while self._running:
            if cap is None or not cap.isOpened():
                if cap: cap.release()
                cap = cv2.VideoCapture(self.url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    time.sleep(3); continue
            ret, f = cap.read()
            if ret:
                with self._lock: self._frame = f
            else:
                cap.release(); cap = None; time.sleep(1)
        if cap: cap.release()
