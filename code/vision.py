import cv2
import numpy as np

from config import (
    SAFETY_MARGIN, MIN_CROP_HEIGHT, MIN_CROP_WIDTH,
    MIN_ASPECT_RATIO, MAX_ASPECT_RATIO, MIN_EDGE_DENSITY,
    ELEVATION_RATIO_THRESHOLD, MIN_BODY_HEIGHT_FOR_CHECK,
)


def valid_person(b):
    """Filter out detections that are too small or wrong aspect ratio."""
    w=b[2]-b[0]; h=b[3]-b[1]
    if h<MIN_CROP_HEIGHT or w<MIN_CROP_WIDTH: return False
    a=h/(w+1e-6)
    return MIN_ASPECT_RATIO<=a<=MAX_ASPECT_RATIO


def edge_den(crop):
    """Edge density filter — rejects blank/uniform crops (false positives)."""
    e=cv2.Canny(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),50,150)
    return np.count_nonzero(e)/(e.shape[0]*e.shape[1]+1e-6)


def person_at_height(bbox, ladder_boxes):
    """
    Returns True if person is elevated via two checks:
    1. Elevation ratio: foot_y / bbox_height < threshold (scale-invariant)
    2. Ladder overlap: foot (y2) is above the midpoint of any
       horizontally-overlapping ladder bbox (person on top 50% of ladder)
    """
    x1, y1, x2, y2 = bbox
    bbox_h = y2 - y1

    if bbox_h >= MIN_BODY_HEIGHT_FOR_CHECK:
        if (y2 / bbox_h) < ELEVATION_RATIO_THRESHOLD:
            return True

    for (lx1, ly1, lx2, ly2, _) in ladder_boxes:
        if x2 < lx1 or x1 > lx2:
            continue
        if y2 < (ly1 + ly2) / 2:
            return True

    return False


def annotate(frame, tracks, vstate, vehicles, ladders=None):
    out = frame.copy()
    for (vc,vx1,vy1,vx2,vy2) in vehicles:
        m=SAFETY_MARGIN
        cv2.rectangle(out,(vx1-m,vy1-m),(vx2+m,vy2+m),(0,255,180),1)
        cv2.rectangle(out,(vx1,vy1),(vx2,vy2),(0,200,255),2)
    for (lx1,ly1,lx2,ly2,lconf) in (ladders or []):
        cv2.rectangle(out,(lx1,ly1),(lx2,ly2),(0,255,255),2)
        label=f"Ladder {lconf:.0%}"
        (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
        cv2.rectangle(out,(lx1,ly1-th-8),(lx1+tw+6,ly1),(0,255,255),-1)
        cv2.putText(out,label,(lx1+3,ly1-4),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1,cv2.LINE_AA)
    for (tid,_,bbox) in tracks:
        x1,y1,x2,y2=bbox; vs=vstate.get(tid,{})
        h=vs.get("helmet","?"); cr=vs.get("crane",False); ah=vs.get("at_height",False)
        col=(0,0,255) if h=="no_helmet" or cr or ah else (0,200,0) if h=="helmet" else (255,255,0)
        cv2.rectangle(out,(x1,y1),(x2,y2),col,4)
        parts=["ID:%d"%tid]
        if h=="no_helmet": parts.append("NO HELMET")
        elif h=="helmet": parts.append("helmet")
        if cr: parts.append("DANGER")
        if ah: parts.append("AT HEIGHT")
        lb=" | ".join(parts)
        (tw,th),_=cv2.getTextSize(lb,cv2.FONT_HERSHEY_SIMPLEX,0.45,1)
        cv2.rectangle(out,(x1,y1-th-6),(x1+tw+4,y1),col,-1)
        cv2.putText(out,lb,(x1+2,y1-3),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1)
    return out
