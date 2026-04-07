#!/usr/bin/env python3
"""Quick test — send to ESP32 (Cam-102) first, then HTTP speaker (Cam-100)."""

import socket
import requests

# ── ESP32 Speaker (Cam-102) ────────────────────────────────────────────────────
ESP32_IP   = "192.168.0.201"
ESP32_PORT = 5000
ESP32_CMDS = ["PLAY:5"]   # NO_HELMET, CRANE, HEIGHT_HARNESS

print("=" * 50)
print("Testing ESP32 Speaker (Cam-102) — 192.168.0.201")
print("=" * 50)
for cmd in ESP32_CMDS:
    try:
        print(f"Sending {cmd} to {ESP32_IP}:{ESP32_PORT}...")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(5)
            s.connect((ESP32_IP, ESP32_PORT))
            s.sendall((cmd + "\n").encode())
            resp = s.recv(1024)
            print(f"Response: {resp.decode().strip()}")
    except Exception as e:
        print(f"ESP32 error ({cmd}): {e}")

# ── HTTP Network Speaker (Cam-100) ─────────────────────────────────────────────
SPEAKER_IP = "192.168.0.200"
USERNAME   = "admin"
PASSWORD   = "SPK1@autonex2050"
VOLUME     = 1
WAV_FILE   = "0001.wav"

print()
print("=" * 50)
print("Testing HTTP Network Speaker (Cam-100) — 192.168.0.200")
print("=" * 50)
try:
    sess = requests.Session()
    print(f"Logging in to {SPEAKER_IP}...")
    r = sess.post(f"http://{SPEAKER_IP}/action/login",
                  data={"username": USERNAME, "password": PASSWORD}, timeout=5)
    print(f"Login: {r.status_code} {r.text.strip()}")

    print(f"Playing {WAV_FILE} at volume {VOLUME}...")
    r = sess.get(f"http://{SPEAKER_IP}/cgi-bin/incontrol.cgi",
                 params={"oper": "play", "act": "play",
                         "file": WAV_FILE, "mode": "noloop", "vol": VOLUME},
                 timeout=5)
    print(f"Play:  {r.status_code} {r.text.strip()}")
except Exception as e:
    print(f"HTTP Speaker error: {e}")
