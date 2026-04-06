"""HTTP network speaker manager — queue depth <= 1, plays while violations active."""
import threading
import time
import logging

import requests

from .config import (
    SPEAKER_CAMERA_MAP, SPEAKER_USER, SPEAKER_PASS,
    SPEAKER_VOLUME,
    SOUND_MAP, SOUND_PRIORITY, ALERT_CLIP_DURATION,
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

    def play(self, filename: str):
        """Play a WAV file already stored on the device."""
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


class SpeakerManager:
    """
    Per-camera speaker. Plays violation clips on repeat while violations are active.
    Stops immediately when no violations remain (empty set passed to set_violations).
    Queue depth <= 1: calling set_violations while playing just updates the active set.
    Cameras without a SPEAKER_CAMERA_MAP entry are silently skipped.
    """

    def __init__(self):
        self._sessions: dict[str, _SpeakerSession] = {}
        self._cam_state: dict = {}   # cam_name -> {violations, playing, stop}
        self._lock = threading.Lock()

        # Pre-login and upload WAVs for all mapped cameras
        for cam_name, ip in SPEAKER_CAMERA_MAP.items():
            sess = _SpeakerSession(ip)
            self._sessions[cam_name] = sess
            threading.Thread(target=sess.setup, daemon=True).start()

    def set_violations(self, cam_name: str, violation_types: set):
        """Update active violations for a camera. Pass empty set to stop."""
        if cam_name not in self._sessions:
            return

        with self._lock:
            prev = self._cam_state.get(cam_name)

            if not violation_types:
                if prev:
                    prev["violations"] = set()
                    prev["stop"]       = True
                return

            if prev and prev["playing"]:
                prev["violations"] = set(violation_types)
                prev["stop"]       = False
                return

            self._cam_state[cam_name] = {
                "violations": set(violation_types),
                "playing":    True,
                "stop":       False,
            }

        sess = self._sessions[cam_name]
        threading.Thread(target=self._play_loop, args=(cam_name, sess), daemon=True).start()

    def clear(self, cam_name: str):
        """Immediately stop all alerts for this camera."""
        with self._lock:
            state = self._cam_state.get(cam_name)
            if state:
                state["violations"] = set()
                state["stop"]       = True
        sess = self._sessions.get(cam_name)
        if sess:
            sess.stop()

    def _play_loop(self, cam_name: str, sess: _SpeakerSession):
        while True:
            with self._lock:
                state = self._cam_state.get(cam_name)
                if not state or state["stop"] or not state["violations"]:
                    if state:
                        state["playing"] = False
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
                        if state:
                            state["playing"] = False
                        return

                wav = SOUND_MAP.get(vtype)
                if not wav:
                    continue

                sess.play(wav)
                log.info("[SPEAKER] %s played %s (%s)", cam_name, wav, vtype)
                time.sleep(ALERT_CLIP_DURATION)
