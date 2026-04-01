import socket
import threading
import logging

from config import ESP32_CAMERA_MAP, ESP32_PORT, SOUND_MAP, SOUND_PRIORITY

log = logging.getLogger("pipeline")


class SpeakerManager:
    """
    Per-camera ESP32 speaker. Queue depth <= 1.
    Plays violations sequentially in priority order, loops while active.
    Cameras not in ESP32_CAMERA_MAP are silently ignored.
    """

    def __init__(self):
        self._cam_state = {}   # cam_name -> {violations, playing, stop}
        self._lock = threading.Lock()

    def set_violations(self, cam_name, violation_types):
        """Update active violations for a camera. Pass empty set to clear."""
        ip = ESP32_CAMERA_MAP.get(cam_name)
        if not ip:
            return

        with self._lock:
            prev = self._cam_state.get(cam_name)
            if not violation_types:
                if prev:
                    prev["violations"] = set()
                    prev["stop"] = True
                return
            if prev and prev["playing"]:
                prev["violations"] = set(violation_types)
                prev["stop"] = False
                return
            self._cam_state[cam_name] = {
                "violations": set(violation_types),
                "playing": True,
                "stop": False,
            }

        threading.Thread(target=self._play_loop, args=(cam_name, ip), daemon=True).start()

    def _play_loop(self, cam_name, ip):
        while True:
            with self._lock:
                state = self._cam_state.get(cam_name)
                if not state or state["stop"] or not state["violations"]:
                    if state: state["playing"] = False
                    return
                active = sorted(
                    state["violations"],
                    key=lambda v: SOUND_PRIORITY.index(v) if v in SOUND_PRIORITY else -1,
                    reverse=True,
                )

            for vtype in active:
                with self._lock:
                    state = self._cam_state.get(cam_name)
                    if not state or state["stop"] or not state["violations"]:
                        if state: state["playing"] = False
                        return
                cmd = SOUND_MAP.get(vtype)
                if not cmd: continue
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                        s.settimeout(5)
                        s.connect((ip, ESP32_PORT))
                        s.sendall((cmd + "\n").encode())
                        s.recv(1024)
                except Exception as e:
                    log.debug("[SPEAKER] %s %s: %s", cam_name, cmd, e)

    def clear(self, cam_name):
        with self._lock:
            state = self._cam_state.get(cam_name)
            if state:
                state["violations"] = set()
                state["stop"] = True
