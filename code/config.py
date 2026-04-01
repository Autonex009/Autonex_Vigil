import warnings
warnings.filterwarnings("ignore", message=r".*np\.bool\b.*",    category=DeprecationWarning)
warnings.filterwarnings("ignore", message=r".*np\.int\b.*",     category=DeprecationWarning)
warnings.filterwarnings("ignore", message=r".*np\.float\b.*",   category=DeprecationWarning)
warnings.filterwarnings("ignore", message=r".*np\.complex\b.*", category=DeprecationWarning)

import os
os.environ["ULTRALYTICS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# ── Model paths ────────────────────────────────────────────────────────────────
YOLO_MODEL_PATH   = "/home/autonex/Desktop/FINSAFE/main/models/yolov8m_fp16.engine"
VIT_MODEL_PATH    = "/home/autonex/Desktop/FINSAFE/main/models/vit_helmet_fp16.engine"
LADDER_MODEL_PATH = "/home/autonex/Desktop/FINSAFE/main/models/customyolobest_fp16.engine"

# ── Dashboard API ──────────────────────────────────────────────────────────────
API_BASE_URL = "https://thermax-safety.autonexai360.com"
API_TOKEN    = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0eXAiOiJqZXRzb24iLCJzdWIiOiJiZmU5YWU1OS0yYmM3LTQ0YjAtYjExZi1kNjRmYTEyNzJjMmYiLCJpYXQiOjE3NzQyNzEyNTB9.zVd6Mor0q2madVjSClaS1ebghyjhSKdmJ3ynJyorSiU"

# ── Camera UUIDs ───────────────────────────────────────────────────────────────
CAMERA_IDS = [
    "f7f75ff5-d382-416b-84ab-7acbd9485a6f",
    "4d6ce624-a211-42e2-95f2-dd1099a794cf",
    #"6df3e38d-328b-4aec-a5e6-b68d6d5f7efd",
]

# ── RTSP streams ───────────────────────────────────────────────────────────────
CAMERAS = [
    {"id_idx": 0, "url": "rtsp://admin:Autonex$2025@192.168.0.100:554/cam/realmonitor?channel=1&subtype=0", "name": "Cam-100"},
    {"id_idx": 1, "url": "rtsp://admin:Autonex$2025@192.168.0.102:554/cam/realmonitor?channel=1&subtype=0", "name": "Cam-102"},
    #{"id_idx": 2, "url": "rtsp://admin:Autonex$2025@192.168.0.117:554/Streaming/Channels/101",              "name": "Cam-117"},
]

# ── ESP32 Speaker ──────────────────────────────────────────────────────────────
ESP32_CAMERA_MAP = {
    "Cam-100":   "192.168.0.62",
    "Cam-100-1": "192.168.0.62",
    "Cam-100-2": "192.168.0.62",
    # "Cam-102": "192.168.10.3",
    # "Cam-117": "192.168.10.4",
}
ESP32_PORT     = 5000
SOUND_MAP      = {"NO_HELMET": "PLAY:1", "CRANE": "PLAY:2", "HEIGHT_HARNESS": "PLAY:3"}
SOUND_PRIORITY = ["NO_HELMET", "HEIGHT_HARNESS", "CRANE"]   # higher index = higher priority

# ── Detection thresholds ───────────────────────────────────────────────────────
PERSON_CONF     = 0.55
VEHICLE_CONF    = 0.40
HELMET_CONF_MIN = 0.50
PERSON_CLASS    = 0
VEHICLE_CLASSES = [2, 5, 7]
SAFETY_MARGIN   = 130
CROP_PAD        = 40

# ── Tracker ────────────────────────────────────────────────────────────────────
EXPIRY_FRAMES     = 60
MAX_MATCH_DIST    = 250
EMA_ALPHA         = 0.2
WEIGHT_APPEARANCE = 40
WEIGHT_IOU        = 40
WEIGHT_SPATIAL    = 10
WEIGHT_SIZE       = 10

# ── Detection filters ──────────────────────────────────────────────────────────
MIN_CROP_HEIGHT  = 60
MIN_CROP_WIDTH   = 25
MIN_ASPECT_RATIO = 1.0
MAX_ASPECT_RATIO = 5.5
MIN_EDGE_DENSITY = 0.03

# ── Pan detection ──────────────────────────────────────────────────────────────
PAN_THRESHOLD       = 3.0
PAN_CONSECUTIVE     = 4
PAN_STOP_FRAMES     = 3
SCENE_CHANGE_THRESH = 30

# ── Processing ─────────────────────────────────────────────────────────────────
HEARTBEAT_SEC    = 30
SNAPSHOT_MAX_W   = 640
SNAPSHOT_QUALITY = 60

# ── Ladder detection ───────────────────────────────────────────────────────────
LADDER_CONF          = 0.70
LADDER_MAX_AREA_FRAC = 0.10   # discard bbox covering > 10% of frame
LADDER_CLASS         = 82

# ── Bbox widening (horizontal, person detections only) ─────────────────────────
BBOX_PAD_X = 12

# ── Height / elevation detection ──────────────────────────────────────────────
ELEVATION_RATIO_THRESHOLD = 2.8   # foot_y / bbox_height; lower = elevated
MIN_BODY_HEIGHT_FOR_CHECK = 60    # ignore tiny/far-away detections

VEHICLE_LABELS = {2: "Car", 5: "Bus", 7: "Truck"}
