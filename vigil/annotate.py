"""Frame annotation — draws person, vehicle, ladder boxes and zone polygons."""
import cv2
import numpy as np

from .config import SAFETY_MARGIN

# ── annotation style ──────────────────────────────────────────────────────────
_BOX_THICKNESS   = 3        # person bbox border thickness
_CORNER_LEN      = 22       # length of corner bracket lines
_CORNER_THICK    = 5        # corner bracket thickness
_FONT            = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE      = 0.72     # label text size
_FONT_THICK      = 2        # label text stroke thickness
_PAD             = 6        # label background padding (px)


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


def _corner_brackets(out, x1, y1, x2, y2, col, length, thick):
    """Draw four corner L-brackets instead of a full box — stand out on any background."""
    tl, tr, bl, br = (x1, y1), (x2, y1), (x1, y2), (x2, y2)
    for (cx, cy), (dx, dy) in [
        (tl, ( 1,  1)),
        (tr, (-1,  1)),
        (bl, ( 1, -1)),
        (br, (-1, -1)),
    ]:
        cv2.line(out, (cx, cy), (cx + dx * length, cy),            col, thick)
        cv2.line(out, (cx, cy), (cx,               cy + dy * length), col, thick)


def _label(out, x1, y1, text, col):
    """Draw a filled label badge above the box with a black drop-shadow for legibility."""
    (tw, th), baseline = cv2.getTextSize(text, _FONT, _FONT_SCALE, _FONT_THICK)
    bx1 = x1
    by1 = y1 - th - _PAD * 2 - baseline
    bx2 = x1 + tw + _PAD * 2
    by2 = y1

    # Clamp so label stays inside frame
    H, W = out.shape[:2]
    if by1 < 0:
        by1, by2 = y1, y1 + th + _PAD * 2 + baseline

    # Filled background
    cv2.rectangle(out, (bx1, by1), (bx2, by2), col, -1)
    # Thin black border around badge
    cv2.rectangle(out, (bx1, by1), (bx2, by2), (0, 0, 0), 1)

    tx, ty = bx1 + _PAD, by2 - _PAD - baseline
    # Drop-shadow (black, offset 1 px)
    cv2.putText(out, text, (tx + 1, ty + 1), _FONT, _FONT_SCALE, (0, 0, 0), _FONT_THICK + 1, cv2.LINE_AA)
    # Main text (white)
    cv2.putText(out, text, (tx, ty),         _FONT, _FONT_SCALE, (255, 255, 255), _FONT_THICK, cv2.LINE_AA)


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
        lbl = f"Ladder {lconf:.0%}"
        (tw, th), _ = cv2.getTextSize(lbl, _FONT, 0.55, 1)
        cv2.rectangle(out, (lx1, ly1-th-8), (lx1+tw+6, ly1), (0, 255, 255), -1)
        cv2.putText(out, lbl, (lx1+3, ly1-4), _FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # Person boxes
    for (tid, _, bbox) in tracks:
        x1, y1, x2, y2 = bbox
        vs = vstate.get(tid, {})
        h  = vs.get("helmet",         "?")
        cr = vs.get("crane",          False)
        ah = vs.get("at_height",      False)
        zi = vs.get("zone_intrusion", False)

        violation = h == "no_helmet" or cr or ah or zi
        col = (0, 0, 255) if violation else (0, 200, 0) if h == "helmet" else (255, 200, 0)

        # Outer black box for contrast against any background colour
        cv2.rectangle(out, (x1-1, y1-1), (x2+1, y2+1), (0, 0, 0), _BOX_THICKNESS + 2)
        # Coloured inner box
        cv2.rectangle(out, (x1, y1), (x2, y2), col, _BOX_THICKNESS)
        # Corner brackets on top for extra pop
        _corner_brackets(out, x1, y1, x2, y2, col, _CORNER_LEN, _CORNER_THICK)

        # Build label
        parts = ["ID %d" % tid]
        if h == "no_helmet": parts.append("NO HELMET")
        elif h == "helmet":  parts.append("HELMET")
        if cr: parts.append("NEAR CRANE")
        if ah: parts.append("AT HEIGHT")
        if zi: parts.append("ZONE INTRUSION")
        _label(out, x1, y1, "  " + "  |  ".join(parts) + "  ", col)

    return out
