"""Speaker manager — supports HTTP network speakers and ESP32 TCP speakers."""
import socket
import threading
import time
import logging

import requests

from .config import (
    SPEAKER_CAMERA_MAP, SPEAKER_USER, SPEAKER_PASS, SPEAKER_VOLUME,
    SOUND_MAP, SOUND_PRIORITY, ALERT_CLIP_DURATION,
    ESP32_CAMERA_MAP, ESP32_PORT, ESP32_SOUND_MAP,
)

log = logging.getLogger("pipeline")


class _SpeakerSession:
    """
    Manages a persistent HTTP session for one speaker device (one IP).
    WAV files are pre-loaded on the device — only login + play/stop needed.
    """

    def __init__(self, ip: str):
        self.ip    = ip
        self._base = f"http://{ip}"
        self._sess = requests.Session()

    def setup(self):
        """Login once at startup."""
        try:
            r = self._sess.post(
                f"{self._base}/action/login",
                data={"username": SPEAKER_USER, "password": SPEAKER_PASS},
                timeout=5,
            )
            if r.status_code == 200:
                log.info("[SPEAKER] %s logged in", self.ip)
            else:
                log.warning("[SPEAKER] Login failed %s HTTP %d", self.ip, r.status_code)
        except Exception as e:
            log.warning("[SPEAKER] Login error %s: %s", self.ip, e)

    def play(self, vtype: str):
        """Look up WAV filename for vtype and play it on the device."""
        filename = SOUND_MAP.get(vtype)
        if not filename:
            return
        try:
            r = self._sess.get(
                f"{self._base}/cgi-bin/incontrol.cgi",
                params={
                    "oper": "play",
                    "act":  "play",
                    "file": filename,
                    "mode": "noloop",
                    "vol":  SPEAKER_VOLUME,
                },
                timeout=5,
            )
            if r.status_code != 200:
                # Session may have expired — re-login and retry once
                log.warning("[SPEAKER] Play %s HTTP %d — re-logging in", filename, r.status_code)
                self.setup()
                self._sess.get(
                    f"{self._base}/cgi-bin/incontrol.cgi",
                    params={"oper": "play", "act": "play", "file": filename,
                            "mode": "noloop", "vol": SPEAKER_VOLUME},
                    timeout=5,
                )
        except Exception as e:
            log.warning("[SPEAKER] Play error %s: %s", filename, e)

    def stop(self):
        """Stop any currently playing audio."""
        try:
            self._sess.get(
                f"{self._base}/cgi-bin/incontrol.cgi",
                params={"oper": "play", "act": "stop"},
                timeout=5,
            )
        except Exception as e:
            log.warning("[SPEAKER] Stop error %s: %s", self.ip, e)


class _Esp32Session:
    """TCP socket speaker — sends PLAY:N commands to ESP32."""

    def __init__(self, ip: str):
        self.ip = ip

    def setup(self):
        log.info("[SPEAKER] ESP32 %s configured", self.ip)

    def play(self, vtype: str):
        cmd = ESP32_SOUND_MAP.get(vtype)
        if not cmd:
            return
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(5)
                s.connect((self.ip, ESP32_PORT))
                s.sendall((cmd + "\n").encode())
                s.recv(1024)
        except Exception as e:
            log.debug("[SPEAKER] ESP32 %s %s: %s", self.ip, cmd, e)

    def stop(self):
        pass   # ESP32 clips are short — no stop needed


class SpeakerManager:
    """
    Per-camera speaker with non-interrupting playback and a single-slot pending queue.

    - A clip that has started playing is NEVER interrupted by a new violation.
    - At most one clip can be pending (waiting to play). If a new violation arrives
      while one is already pending, the higher-priority violation replaces it.
    - Cameras without a SPEAKER_CAMERA_MAP / ESP32_CAMERA_MAP entry are silently skipped.
    """

    def __init__(self):
        self._sessions: dict[str, _SpeakerSession | _Esp32Session] = {}
        self._pending:  dict[str, str | None] = {}   # at-most-one queued violation type
        self._busy:     dict[str, bool]       = {}   # True while a clip is playing/sleeping
        self._lock  = threading.Lock()
        self._ready: dict[str, threading.Event] = {}  # signals worker that pending is set

        for cam_name, ip in SPEAKER_CAMERA_MAP.items():
            self._init_camera(cam_name, _SpeakerSession(ip))

        for cam_name, ip in ESP32_CAMERA_MAP.items():
            self._init_camera(cam_name, _Esp32Session(ip))

    def _init_camera(self, cam_name: str, sess):
        self._sessions[cam_name] = sess
        self._pending[cam_name]  = None
        self._busy[cam_name]     = False
        ev = threading.Event()
        self._ready[cam_name]    = ev
        threading.Thread(target=sess.setup, daemon=True).start()
        threading.Thread(target=self._worker, args=(cam_name, sess, ev), daemon=True).start()

    def set_violations(self, cam_name: str, violation_types: set):
        """
        Update active violations for a camera. Pass an empty set to cancel any
        pending clip. Never interrupts the clip that is currently playing.
        """
        if cam_name not in self._sessions:
            return

        with self._lock:
            if not violation_types:
                self._pending[cam_name] = None
                return

            best = max(
                violation_types,
                key=lambda v: SOUND_PRIORITY.index(v) if v in SOUND_PRIORITY else -1,
            )

            prev     = self._pending[cam_name]
            prev_pri = SOUND_PRIORITY.index(prev) if prev in SOUND_PRIORITY else -1
            best_pri = SOUND_PRIORITY.index(best) if best in SOUND_PRIORITY else -1

            # Only replace the pending slot when the new item is equally or more urgent
            if prev is None or best_pri >= prev_pri:
                self._pending[cam_name] = best

            # Wake the worker only when it is idle (busy means it will pick up
            # pending itself after the current clip's sleep finishes)
            if not self._busy[cam_name]:
                self._ready[cam_name].set()

    def clear(self, cam_name: str):
        """Cancel any pending clip and immediately stop the device's audio output."""
        with self._lock:
            self._pending[cam_name] = None
        sess = self._sessions.get(cam_name)
        if sess:
            sess.stop()

    def _worker(self, cam_name: str, sess, ev: threading.Event):
        while True:
            ev.wait()   # idle until set_violations signals there is work
            ev.clear()

            while True:
                with self._lock:
                    vtype = self._pending[cam_name]
                    if vtype is None:
                        self._busy[cam_name] = False
                        break
                    self._pending[cam_name] = None
                    self._busy[cam_name]    = True

                sess.play(vtype)
                log.info("[SPEAKER] %s played %s", cam_name, vtype)
                time.sleep(ALERT_CLIP_DURATION)   # wait for the full clip to finish
