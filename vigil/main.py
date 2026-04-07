#!/usr/bin/env python3
"""
Autonex Vigil — multi-camera safety pipeline entry point.

Splits cameras evenly across worker processes (one process per group).
Each process loads its own model instances and runs independently.
MJPEG streams are served per-process on sequential ports (8080, 8081, ...).

Usage:
  python3 vigil/main.py                        # all cameras from config, auto process count
  python3 vigil/main.py --procs 3              # force 3 processes
  python3 vigil/main.py --display              # show cv2 windows (single-process only)
  python3 vigil/main.py --multiply 2           # duplicate each camera N times (stress test)
"""
import sys
import os
# Ensure the repo root is on sys.path so 'vigil' is importable however this script is invoked
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import logging
import math
import multiprocessing as mp
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("pipeline")


def _worker(cam_group: list, proc_idx: int, display: bool):
    """Entry point for each worker process."""
    # Re-initialise logging inside the spawned process
    import logging, sys
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [P{proc_idx}][%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    from vigil.pipeline import run
    mjpeg_port = 8080 + proc_idx
    run(cam_group, display=display, mjpeg_port=mjpeg_port)


def _split(cameras: list, n: int) -> list[list]:
    """Split camera list into n roughly-equal groups."""
    size   = math.ceil(len(cameras) / n)
    return [cameras[i:i+size] for i in range(0, len(cameras), size)]


def main():
    from vigil.config import CAMERAS

    p = argparse.ArgumentParser(description="Autonex Vigil multi-camera pipeline")
    p.add_argument("--procs",    type=int, default=0,
                   help="Number of worker processes (default: auto — 1 per 4 cameras)")
    p.add_argument("--multiply", type=int, default=1,
                   help="Duplicate each camera N times for stress testing")
    p.add_argument("--display",  action="store_true",
                   help="Show cv2 preview windows (forces single process)")
    args = p.parse_args()

    # Build camera list
    cams = []
    for cam in CAMERAS:
        for i in range(args.multiply):
            sfx = "" if args.multiply == 1 else "-%d" % (i + 1)
            cams.append({
                "id_idx": cam["id_idx"],
                "url":    cam["url"],
                "name":   cam["name"] + sfx,
            })

    # Determine process count
    if args.display:
        n_procs = 1   # cv2 windows must be in a single process
    elif args.procs > 0:
        n_procs = args.procs
    else:
        n_procs = max(1, math.ceil(len(cams) / 4))   # auto: ~4 cameras per process

    n_procs = min(n_procs, len(cams))   # never more processes than cameras

    groups = _split(cams, n_procs)

    log.info("Cameras: %d | Processes: %d | Groups: %s | Display: %s",
             len(cams), n_procs,
             [len(g) for g in groups],
             args.display)
    for i, g in enumerate(groups):
        log.info("  Process %d (port %d): %s", i, 8080+i, [c["name"] for c in g])

    if n_procs == 1:
        # Run directly in main process (simpler for debugging / display mode)
        _worker(groups[0], proc_idx=0, display=args.display)
    else:
        mp.set_start_method("spawn", force=True)
        procs = [
            mp.Process(target=_worker, args=(group, i, False), daemon=False)
            for i, group in enumerate(groups)
        ]
        for proc in procs:
            proc.start()
        try:
            for proc in procs:
                proc.join()
        except KeyboardInterrupt:
            log.info("Shutting down all processes...")
            for proc in procs:
                proc.terminate()
            for proc in procs:
                proc.join()


if __name__ == "__main__":
    main()
