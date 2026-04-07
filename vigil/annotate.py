"""Frame annotation — draws person, vehicle, ladder boxes and zone polygons."""
import cv2
import numpy as np

from .config import SAFETY_MARGIN


def _draw_zones(out, zones):
    """Draw zone polygons as semi-transparent filled overlay + solid outline."""
    if not zones:
        return
    H, W = out.shape[:2]
    overlay = out.copy()
    for polygon in zones:
        if len(polygon) < 3:
            continue
        pts = np.array(
            [(int(p["x"] * W), int(p["y"] * H)) for p in polygon],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [pts], (0, 0, 255))
        cv2.polylines(out, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
    cv2.addWeighted(overlay, 0.45, out, 0.55, 0, out)


def annotate(frame, tracks, vstate, vehicles, ladders=None, zones=None):
    out = frame.copy()

    # Zone polygons — drawn first so boxes appear on top
    _draw_zones(out, zones)

    # Vehicle safety zones
    for (vc, vx1, vy1, vx2, vy2) in vehicles:
        m = SAFETY_MARGIN
        cv2.rectangle(out, (vx1-m, vy1-m), (vx2+m, vy2+m), (0, 255, 180), 2)
        cv2.rectangle(out, (vx1,   vy1),   (vx2,   vy2),   (0, 200, 255), 3)

    # Ladder boxes
    for (lx1, ly1, lx2, ly2, lconf) in (ladders or []):
        cv2.rectangle(out, (lx1, ly1), (lx2, ly2), (0, 255, 255), 3)
        label = f"Ladder {lconf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (lx1, ly1-th-8), (lx1+tw+6, ly1), (0, 255, 255), -1)
        cv2.putText(out, label, (lx1+3, ly1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # Person boxes
    for (tid, _, bbox) in tracks:
        x1, y1, x2, y2 = bbox
        vs = vstate.get(tid, {})
        h  = vs.get("helmet",         "?")
        cr = vs.get("crane",          False)
        ah = vs.get("at_height",      False)
        zi = vs.get("zone_intrusion", False)

        violation = h == "no_helmet" or cr or ah or zi
        col = (0, 0, 255) if violation else (0, 200, 0) if h == "helmet" else (255, 255, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3)

        parts = ["ID:%d" % tid]
        if h == "no_helmet": parts.append("NO HELMET")
        elif h == "helmet":  parts.append("helmet")
        if cr: parts.append("DANGER")
        if ah: parts.append("AT HEIGHT")
        if zi: parts.append("ZONE INTRUSION")
        label = " | ".join(parts)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, y1-th-6), (x1+tw+4, y1), col, -1)
        cv2.putText(out, label, (x1+2, y1-3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return out
