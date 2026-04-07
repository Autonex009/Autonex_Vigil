# setup_once.py

import speaker_api as spk

spk.login()

# Run ONLY ONCE
spk.change_ip()
spk.reboot()

print("IP changed and device rebooted")
