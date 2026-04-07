# speaker_api.py

import requests
from config import *

session = requests.Session()

def login():
    url = f"http://{SPEAKER_IP}/action/login"
    res = session.post(url, data={
        "username": USERNAME,
        "password": PASSWORD
    })
    print("Login:", res.text)


def upload_wav(file_path):
    url = f"http://{SPEAKER_IP}/action/uploadwav"
    headers = {"Referer": f"http://{SPEAKER_IP}/admin/home.asp"}

    with open(file_path, "rb") as f:
        res = session.post(url, files={"file": f}, headers=headers)

    print("Upload:", res.text)


def play_audio(filename, vol=10):
    url = f"http://{SPEAKER_IP}/cgi-bin/incontrol.cgi"
    params = {
        "oper": "play",
        "act": "play",
        "file": filename,
        "mode": "noloop",
        "vol": vol
    }

    res = session.get(url, params=params)
    print("Play:", res.text)


def stop_audio():
    url = f"http://{SPEAKER_IP}/cgi-bin/incontrol.cgi"
    params = {
        "oper": "play",
        "act": "stop"
    }

    res = session.get(url, params=params)
    print("Stop:", res.text)


def change_ip():
    url = f"http://{SPEAKER_IP}/cgi-bin/configs.cgi"

    data = {
        "oper": "modify",
        "file": "/mnt/config/networksettings.xml",
        "xpath": "root_networking/wan",
        "newparam": [
            {"ip_model": "0"},
            {"ipv4_mode": "1"},
            {"ipv4_static": NEW_IP},
            {"ipv4_subnet": SUBNET},
            {"ipv4_gateway": GATEWAY},
            {"ipv4_static_dns_switch": "1"},
            {"ipv4_dns_1": DNS1},
            {"ipv4_dns_2": DNS2}
        ]
    }

    res = session.post(url, json=data)
    print("Change IP:", res.text)

    # Save config
    session.post(url, json={"oper": "save"})


def reboot():
    url = f"http://{SPEAKER_IP}/cgi-bin/configs.cgi"

    data = {
        "oper": "restart",
        "param": "system"
    }

    res = session.post(url, json=data)
    print("Reboot:", res.text)
