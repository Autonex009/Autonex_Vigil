# set_volume.py

import sys
import re

def set_global_volume(new_volume):
    if 0 <= new_volume <= 15:
        with open("config.py", "r") as f:
            content = f.read()

        # Update the SYSTEM_VOLUME variable in config.py
        new_content = re.sub(
            r'SYSTEM_VOLUME\s*=\s*\d+', 
            f'SYSTEM_VOLUME = {new_volume}', 
            content
        )

        with open("config.py", "w") as f:
            f.write(new_content)
        
        print(f" System volume has been globally completely set to: {new_volume}")
        print("All future audios will play exactly at this volume.")
    else:
        print(" Volume must be between 0 and 15")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        try:
            vol = int(sys.argv[1])
            set_global_volume(vol)
        except ValueError:
            print("Please provide a valid number.")
    else:
        print("Usage: python set_volume.py <volume_level>")
        print("Example: python set_volume.py 12")
