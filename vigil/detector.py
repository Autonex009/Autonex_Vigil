"""YOLO detection helpers — person/vehicle filtering, ladder detection, head visibility."""
import cv2
import numpy as np

from .config import (
    PERSON_CONF, VEHICLE_CONF, PERSON_CLASS, VEHICLE_CLASSES,
    BBOX_PAD_X, LADDER_CONF, LADDER_CLASS, LADDER_MAX_AREA_FRAC,
    MIN_CROP_HEIGHT, MIN_CROP_WIDTH, MIN_ASPECT_RATIO, MAX_ASPECT_RATIO, MIN_EDGE_DENSITY,
    POSE_KEYPOINT_CONF,
)

_FACE_KPT     = [0, 1, 2, 3, 4]   # nose, left_eye, right_eye, left_ear, right_ear
_SHOULDER_KPT = [5, 6]            # left_shoulder, right_shoulder


def valid_person(b) -> bool:
    w = b[2] - b[0]; h = b[3] - b[1]
    if h < MIN_CROP_HEIGHT or w < MIN_CROP_WIDTH:
        return False
    a = h / (w + 1e-6)
    return MIN_ASPECT_RATIO <= a <= MAX_ASPECT_RATIO


def edge_density(crop) -> float:
    e = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 50, 150)
    return np.count_nonzero(e) / (e.shape[0] * e.shape[1] + 1e-6)


def run_yolo(yolo_model, frame):
    """
    Run person+vehicle YOLO on a frame.
    Returns:
        bboxes   — list of (x1,y1,x2,y2) person boxes (padded, filtered)
        vehicles — list of (cls,x1,y1,x2,y2)
    """
    H, W = frame.shape[:2]
    res  = yolo_model(frame, conf=min(PERSON_CONF, VEHICLE_CONF), verbose=False)
    bboxes, vehicles = [], []

    if res[0].boxes is None:
        return bboxes, vehicles

    for box in res[0].boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        cf = float(box.conf[0])

        if cls == PERSON_CLASS and cf >= PERSON_CONF:
            bx1 = max(0, x1 - BBOX_PAD_X)
            bx2 = min(W, x2 + BBOX_PAD_X)
            b   = (bx1, y1, bx2, y2)
            if valid_person(b):
                cr = frame[y1:y2, bx1:bx2]
                if cr.size > 0 and edge_density(cr) >= MIN_EDGE_DENSITY:
                    bboxes.append(b)
        elif cls in VEHICLE_CLASSES and cf >= VEHICLE_CONF:
            vehicles.append((cls, x1, y1, x2, y2))

    return bboxes, vehicles


def person_at_height(bbox, ladder_boxes, vehicles, body_kpts=None) -> tuple[bool, str]:
    """
    Returns (True, source) if person is at elevation, (False, "none") otherwise.

    Uses pose keypoints when available: flags if ANY keypoint has horizontal
    overlap with the ladder/vehicle AND falls within the top 30% of that bbox
    (y < top_edge + height * 0.3).

    Falls back to bbox geometry when no keypoints are available.
    """
    x1, y1, x2, y2 = bbox

    for (lx1, ly1, lx2, ly2, _) in ladder_boxes:
        if x2 < lx1 or x1 > lx2:              # no horizontal overlap
            continue
        ladder_top30 = ly1 + (ly2 - ly1) * 0.3
        if body_kpts:
            if any(lx1 <= kx <= lx2 and ky < ladder_top30 for kx, ky in body_kpts):
                return True, "ladder"
        else:
            # fallback: person bbox overlaps top 30% of ladder
            if y1 < ladder_top30 and y2 > ly1:
                return True, "ladder"

    for (vc, vx1, vy1, vx2, vy2) in vehicles:
        if x2 < vx1 or x1 > vx2:              # no horizontal overlap
            continue
        vehicle_top30 = vy1 + (vy2 - vy1) * 0.3
        if body_kpts:
            if any(vx1 <= kx <= vx2 and ky < vehicle_top30 for kx, ky in body_kpts):
                return True, "vehicle_top"
        else:
            # fallback: feet within top 30% of vehicle
            if y2 < vehicle_top30:
                return True, "vehicle_top"

    return False, "none"


def run_ladder(ladder_model, frame):
    """
    Run ladder YOLO on a frame.
    Returns list of (x1,y1,x2,y2,conf) — boxes covering > LADDER_MAX_AREA_FRAC are discarded.
    """
    H, W      = frame.shape[:2]
    frame_area = H * W
    l_res     = ladder_model(frame, conf=LADDER_CONF, classes=[LADDER_CLASS], verbose=False)
    boxes     = []

    if l_res[0].boxes is None:
        return boxes

    for box in l_res[0].boxes:
        lconf = float(box.conf[0])
        lx1, ly1, lx2, ly2 = box.xyxy[0].tolist()
        if (lx2 - lx1) * (ly2 - ly1) / frame_area > LADDER_MAX_AREA_FRAC:
            continue
        boxes.append((int(lx1), int(ly1), int(lx2), int(ly2), lconf))

    return boxes


def get_pose_results(pose_model, frame, bboxes) -> tuple:
    """
    Run YOLOv8-pose ONCE and return both:
      head_vis  — list[bool]: True if head is visible for each bbox
      body_kpts — list[list[(x,y)]]: confident keypoint pixel coords per bbox
                  (all 17 keypoints with conf >= POSE_KEYPOINT_CONF)
                  Empty list if no pose match found → caller falls back to bbox geometry.

    If pose_model is None, returns ([True]*N, [[]]*N).
    """
    n = len(bboxes)
    if pose_model is None or not bboxes:
        return [True] * n, [[] for _ in range(n)]

    results = pose_model(frame, verbose=False)
    if not results or results[0].keypoints is None or len(results[0].boxes) == 0:
        return [True] * n, [[] for _ in range(n)]

    pose_boxes = results[0].boxes.xyxy.cpu().numpy()      # (N, 4)
    pose_kpts  = results[0].keypoints.data.cpu().numpy()  # (N, 17, 3)

    def _iou(a, b):
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter == 0:
            return 0.0
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / (union + 1e-6)

    head_vis  = []
    body_kpts = []

    for bbox in bboxes:
        best_iou   = 0.3
        h_vis      = True    # no pose match → benefit of the doubt; geometric guards in helmet.py still filter clipped/tiny persons
        kpt_coords = []

        for pi in range(len(pose_boxes)):
            iou = _iou(bbox, pose_boxes[pi])
            if iou > best_iou:
                best_iou = iou
                kpts = pose_kpts[pi]   # (17, 3): x, y, conf
                # Head visibility
                face_vis = any(float(kpts[k][2]) >= POSE_KEYPOINT_CONF for k in _FACE_KPT)
                h_vis    = face_vis
                # All confident keypoints (for zone intrusion)
                kpt_coords   = [
                    (int(kpts[k][0]), int(kpts[k][1]))
                    for k in range(17)
                    if float(kpts[k][2]) >= POSE_KEYPOINT_CONF
                ]

        head_vis.append(h_vis)
        body_kpts.append(kpt_coords)

    return head_vis, body_kpts


def get_head_visibility(pose_model, frame, bboxes) -> list:
    """Backwards-compatible wrapper — returns head_vis only."""
    head_vis, _ = get_pose_results(pose_model, frame, bboxes)
    return head_vis
