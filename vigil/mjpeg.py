"""MJPEG HTTP server — serves live annotated frames per camera at /<cam-name>."""
import time
import threading
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

log = logging.getLogger("pipeline")

_frames: dict[str, bytes] = {}   # cam_name -> latest JPEG bytes
_lock   = threading.Lock()


def update(cam_name: str, frame):
    """Push a new frame for a camera (call from pipeline thread)."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    if ok:
        with _lock:
            _frames[cam_name] = buf.tobytes()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass   # suppress access logs

    def do_GET(self):
        cam = self.path.lstrip("/")

        if not cam:
            # Index page — wait up to 8s for at least one camera frame
            for _ in range(16):
                with _lock:
                    names = list(_frames.keys())
                if names:
                    break
                time.sleep(0.5)
            body = (
                "<html><head><meta http-equiv='refresh' content='3'></head>"
                "<body><h3>Live Streams</h3><ul>"
                + "".join(f'<li><a href="/{n}">{n}</a></li>' for n in names)
                + ("" if names else "<li>No streams yet — refreshing...</li>")
                + "</ul></body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body.encode())
            return

        # Wait up to 8s for the requested camera to have a frame
        for _ in range(16):
            with _lock:
                ready = cam in _frames
            if ready:
                break
            time.sleep(0.5)

        if cam not in _frames:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(f"Camera '{cam}' not found or not yet streaming.".encode())
            return

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with _lock:
                    data = _frames.get(cam)
                if data:
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                    )
                time.sleep(0.04)   # ~25 fps cap
        except (BrokenPipeError, ConnectionResetError):
            pass


def start(port: int = 8080):
    srv = ThreadingHTTPServer(("0.0.0.0", port), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("[MJPEG] Streaming at http://0.0.0.0:%d/", port)
