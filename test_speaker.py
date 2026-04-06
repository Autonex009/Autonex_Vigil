#!/usr/bin/env python3
"""Quick test — login to speaker and play 0001.wav once."""

import requests

SPEAKER_IP  = "192.168.0.101"
USERNAME    = "admin"
PASSWORD    = "admin"
VOLUME      = 1        # low volume for test (0–15)
WAV_FILE    = "0004.wav"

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
