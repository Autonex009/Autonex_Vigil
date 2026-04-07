"""RTSP frame grabber — runs a background thread per camera."""
import time
import threading
import logging
import cv2

log = logging.getLogger("pipeline")


class FrameGrabber:
    def __init__(self, url: str, name: str):
        self.url  = url
        self.name = name
        self._frame   = None
        self._lock    = threading.Lock()
        self._running = False
        self.ok       = False

    def start(self) -> bool:
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        for _ in range(50):
            time.sleep(0.1)
            if self._frame is not None:
                self.ok = True
                log.info("[%s] Stream opened", self.name)
                return True
        log.error("[%s] No frames in 5s — stream may be offline", self.name)
        return False

    def get_frame(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def stop(self):
        self._running = False

    def _loop(self):
        cap          = None
        fail_streak  = 0
        while self._running:
            if cap is None or not cap.isOpened():
                if cap:
                    cap.release()
                cap = cv2.VideoCapture(self.url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    fail_streak += 1
                    time.sleep(3 if fail_streak <= 3 else 30)
                    continue
                fail_streak = 0
            ret, frame = cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
            else:
                cap.release()
                cap = None
                time.sleep(1)
        if cap:
            cap.release()
