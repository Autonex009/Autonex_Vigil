import os
os.environ["ULTRALYTICS_OFFLINE"]  = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"]  = "1"

# ── Model paths ────────────────────────────────────────────────────────────────
YOLO_MODEL_PATH   = "/home/autonex/Autonex_Vigil/models/yolov8m_fp16.engine"
VIT_MODEL_PATH    = "/home/autonex/Autonex_Vigil/models/vit_helmet_fp32.engine"
LADDER_MODEL_PATH = "/home/autonex/Autonex_Vigil/models/customyolobest_fp16.engine"

# ── Dashboard API ──────────────────────────────────────────────────────────────
API_BASE_URL = "https://thermax-safety.autonexai360.com"
API_TOKEN    = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0eXAiOiJqZXRzb24iLCJzdWIiOiJiZmU5YWU1OS0yYmM3LTQ0YjAtYjExZi1kNjRmYTEyNzJjMmYiLCJpYXQiOjE3NzQyNzEyNTB9.zVd6Mor0q2madVjSClaS1ebghyjhSKdmJ3ynJyorSiU"


# ── Camera UUIDs (one per physical camera) ─────────────────────────────────────
CAMERA_IDS = [
    "f7f75ff5-d382-416b-84ab-7acbd9485a6f",
    "4d6ce624-a211-42e2-95f2-dd1099a794cf",
    # "6df3e38d-328b-4aec-a5e6-b68d6d5f7efd",
]

# ── RTSP streams ───────────────────────────────────────────────────────────────
CAMERAS = [
    {"id_idx": 0, "url": "rtsp://admin:Autonex$2025@192.168.0.206:554/cam/realmonitor?channel=1&subtype=0", "name": "Cam-100"},
    {"id_idx": 1, "url": "rtsp://admin:Autonex$2025@192.168.0.102:554/cam/realmonitor?channel=1&subtype=0", "name": "Cam-102"},
#    {"id_idx": 2, "url": "rtsp://admin:Autonex$2025@192.168.0.117:554/Streaming/Channels/101", "name": "Cam-117"},
]

# # ── Video file input — 12-stream stress test ───────────────────────────────────
# _V1 = "/home/autonex/Downloads/input_videos-20260403T064424Z-1-001/input_videos/D06_20260217085959.mp4"
# _V2 = "/home/autonex/Downloads/input_videos-20260403T064424Z-1-001/input_videos/D06_20260217094219.mp4"
# CAMERAS = [
#     {"id_idx": 0, "url": _V1, "name": "Cam-01"},
#     {"id_idx": 0, "url": _V2, "name": "Cam-02"},
#     {"id_idx": 0, "url": _V1, "name": "Cam-03"},
#     {"id_idx": 0, "url": _V2, "name": "Cam-04"},
#     {"id_idx": 0, "url": _V1, "name": "Cam-05"},
#     {"id_idx": 0, "url": _V2, "name": "Cam-06"},
#     {"id_idx": 0, "url": _V1, "name": "Cam-07"},
#     {"id_idx": 0, "url": _V2, "name": "Cam-08"},
#     {"id_idx": 0, "url": _V1, "name": "Cam-09"},
#     {"id_idx": 0, "url": _V2, "name": "Cam-10"},
#     {"id_idx": 0, "url": _V1, "name": "Cam-11"},
#     {"id_idx": 0, "url": _V2, "name": "Cam-12"},
# ]

# ── ESP32 Speaker (TCP socket) ─────────────────────────────────────────────────
ESP32_CAMERA_MAP = {
    "Cam-100": "192.168.0.201",
}
ESP32_PORT      = 5000
ESP32_SOUND_MAP = {"NO_HELMET": "PLAY:1", "CRANE": "PLAY:2", "NO_HELMET_NEAR_CRANE": "PLAY:2", "HEIGHT_HARNESS": "PLAY:3", "ZONE_INTRUSION": "PLAY:5"}

# ── Network Speaker (HTTP API) ─────────────────────────────────────────────────
SPEAKER_CAMERA_MAP = {
    "Cam-100": "192.168.0.200",
}
SPEAKER_USER        = "admin"
SPEAKER_PASS        = "SPK1@autonex2050"
SPEAKER_VOLUME      = 1   # 0–15
SOUND_MAP           = {"NO_HELMET": "0001.wav", "CRANE": "0002.wav", "NO_HELMET_NEAR_CRANE": "0002.wav", "HEIGHT_HARNESS": "0003.wav", "ZONE_INTRUSION": "0005.wav"}
SOUND_PRIORITY      = ["NO_HELMET", "HEIGHT_HARNESS", "CRANE", "NO_HELMET_NEAR_CRANE", "ZONE_INTRUSION"]   # higher index = higher priority
ALERT_CLIP_DURATION = 10   # seconds — speaker plays async; sleep paces clip playback

# ── Detection thresholds ───────────────────────────────────────────────────────
PERSON_CONF     = 0.40
VEHICLE_CONF    = 0.40
HELMET_CONF_MIN = 0.75
PERSON_CLASS    = 0
VEHICLE_CLASSES = [2, 5, 7]
SAFETY_MARGIN   = 130
CROP_PAD        = 40

# ── Tracker ────────────────────────────────────────────────────────────────────
EXPIRY_FRAMES     = 20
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

# ── Helmet classification guards ───────────────────────────────────────────────
HEAD_MARGIN       = 30   # px — skip helmet if bbox top is within this many px of frame top
MIN_HELMET_CROP_H = 80   # px — skip helmet if crop height is below this (too small/distant)

# ── Pan detection ──────────────────────────────────────────────────────────────
PAN_THRESHOLD       = 3.0
PAN_CONSECUTIVE     = 4
PAN_STOP_FRAMES     = 3
SCENE_CHANGE_THRESH = 30

# ── Processing / API ───────────────────────────────────────────────────────────
PEOPLE_PROCESS_INTERVAL   = 3.0   # seconds between inference frames when people are present
NOPEOPLE_PROCESS_INTERVAL = 1.0   # seconds between inference frames when scene is empty
GRABBER_DECODE_FPS        = 2.0   # BGR decodes per second per camera (grab runs at full stream FPS)
HEARTBEAT_SEC    = 30
SNAPSHOT_MAX_W   = 640
SNAPSHOT_QUALITY = 60
CONFIG_POLL_SEC       = 10
SNAPSHOT_FAST_POLL_SEC = 5   # interval for detecting snapshotRequested quickly

# ── Ladder detection ───────────────────────────────────────────────────────────
LADDER_CONF          = 0.5
LADDER_MAX_AREA_FRAC = 0.70
LADDER_CLASS         = 82

# ── Pose model (head visibility check) ────────────────────────────────────────
# Set to a yolov8n-pose.engine path once converted; leave empty to disable.
POSE_MODEL_PATH    = "/home/autonex/Autonex_Vigil/models/yolov8n-pose.engine"
POSE_KEYPOINT_CONF = 0.3   # min keypoint confidence to count as visible

# ── Bbox widening (horizontal, person detections only) ─────────────────────────
BBOX_PAD_X = 12

# ── Height / elevation detection (silenced — unreliable) ──────────────────────
ELEVATION_RATIO_THRESHOLD = 2.8
MIN_BODY_HEIGHT_FOR_CHECK = 60

# ── Misc ───────────────────────────────────────────────────────────────────────
VEHICLE_LABELS = {2: "Car", 5: "Bus", 7: "Truck"}
VIOLATIONS_DIR = "/home/autonex/Autonex_Vigil/violations"
