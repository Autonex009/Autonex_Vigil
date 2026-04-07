# run_system.py

import os
import sys
import speaker_api as spk
from config import SYSTEM_VOLUME

# Define your 4 audio alerts
ALERTS = {
    "1": {"file": "0001.wav", "desc": "Please wear a helmet"},
    "2": {"file": "0002.wav", "desc": "Helmet near a crane"},
    "3": {"file": "0003.wav", "desc": "Safety harness"},
    "4": {"file": "0004.wav", "desc": "Suspended load"},
    "stop": {"desc": "Stop Audio"}
}


def login():
    spk.login()


def play_alert(alert_id, vol=SYSTEM_VOLUME):
    if alert_id not in ALERTS:
        print("Unknown alert ID")
        return

    alert = ALERTS[alert_id]

    if alert_id == "stop":
        login()
        print("Stopping audio playback...")
        spk.stop_audio()
        return

    filepath = os.path.join("wav", alert["file"])
    filename = alert["file"]

    print(f"Playing: {alert['desc']} ({filename}) at System Volume: {vol}")
    login()
    spk.upload_wav(filepath)
    spk.play_audio(filename, vol=vol)


def upload_wav_file(filepath):
    if not os.path.isfile(filepath):
        print(f"File not found: {filepath}")
        return False

    print(f"Uploading: {filepath}")
    login()
    spk.upload_wav(filepath)
    return True


def upload_all_wavs(directory="wav"):
    if not os.path.isdir(directory):
        print(f"Directory not found: {directory}")
        return

    wav_files = [f for f in sorted(os.listdir(directory)) if f.lower().endswith(".wav")]
    if not wav_files:
        print(f"No WAV files found in {directory}")
        return

    for filename in wav_files:
        upload_wav_file(os.path.join(directory, filename))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        command = sys.argv[1]

        if command == "upload":
            if len(sys.argv) == 2:
                upload_all_wavs()
            else:
                filepath = sys.argv[2]
                if not os.path.isabs(filepath):
                    filepath = os.path.join("wav", filepath)
                upload_wav_file(filepath)
        else:
            vol = int(sys.argv[2]) if len(sys.argv) > 2 else SYSTEM_VOLUME
            play_alert(command, vol=vol)
    else:
        print("Usage: python run_system.py <id>|upload [wav_filename]")
        print("Presets:")
        for key, info in ALERTS.items():
            print(f"  {key} -> {info['desc']}")
        print("  upload -> upload all WAV files from wav/ to the speaker")
        print("  upload <filename> -> upload a single WAV from wav/ to the speaker")

