"""RTSP frame grabber — runs a background thread per camera.

Uses cap.grab() (fast — reads compressed packet, no decode) in a tight loop
to keep the RTSP connection alive and the network buffer drained, then calls
cap.retrieve() (actual BGR decode) only every `grab_interval` grabs.

This keeps the connection healthy at full stream FPS while reducing
GPU/CPU decode bandwidth to GRABBER_DECODE_FPS (default 2 fps).
For 12 cameras at 30fps: 360 decoded frames/sec → 24 decoded frames/sec.
"""
import time
import threading
import logging
import cv2

from .config import GRABBER_DECODE_FPS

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
        cap           = None
        fail_streak   = 0
        grab_count    = 0
        grab_interval = max(1, int(round(30.0 / GRABBER_DECODE_FPS)))  # default before connect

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
                grab_count  = 0
                # Query actual stream FPS to set grab_interval correctly
                stream_fps = cap.get(cv2.CAP_PROP_FPS)
                if stream_fps <= 0 or stream_fps > 120:
                    stream_fps = 30.0
                grab_interval = max(1, int(round(stream_fps / GRABBER_DECODE_FPS)))
                log.info("[%s] stream=%.0ffps  decode every %d grabs → %.1f fps decoded",
                         self.name, stream_fps, grab_interval, stream_fps / grab_interval)

            # Fast grab — reads compressed RTP packet, no BGR decode, no RAM transfer
            ret = cap.grab()
            if not ret:
                cap.release()
                cap = None
                time.sleep(1)
                continue

            grab_count += 1
            if grab_count >= grab_interval:
                grab_count = 0
                ok, frame = cap.retrieve()   # decode to BGR only here
                if ok:
                    with self._lock:
                        self._frame = frame
