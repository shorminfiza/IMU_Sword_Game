"""Central settings for BioWave IMU. IMU only: nothing here refers to muscle signals."""
import os

APP_NAME = "BioWave IMU"
ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(ROOT, "datasets")
MODELS_DIR = os.path.join(ROOT, "trained_models")
LOGS_DIR = os.path.join(ROOT, "logs")
DEVICE_SECRET_PATH = os.path.join(ROOT, "device_secret.json")

# Transport (must match the firmware)
USB_BAUD = 921600
WIFI_STREAM_PORT = 5000
WIFI_CONTROL_PORT = 5001

# Stream handling
STALE_AFTER_S = 2.0          # no packets for this long: reconnect
RECONNECT_EVERY_S = 1.5
FIRST_PACKET_S = 6.0         # grace period right after opening the link
BUFFER_SECONDS = 20.0

# Gestures
GESTURES = ["UP", "DOWN", "LEFT", "RIGHT"]
REST = "REST"
LABELS = GESTURES + [REST]

# Sensor fields a device may supply. Only those actually received are stored.
ORIENTATION_FIELDS = ["roll", "pitch", "yaw"]                 # degrees, fused on the BNO080
ACCEL_FIELDS = ["acc_x", "acc_y", "acc_z"]                    # m/s^2
GYRO_FIELDS = ["gyro_x", "gyro_y", "gyro_z"]                  # deg/s
ALL_FIELDS = ORIENTATION_FIELDS + ACCEL_FIELDS + GYRO_FIELDS

# Preprocessing (configurable on the Training page; saved inside every model)
RESAMPLE_HZ = 100.0
WINDOW_S = 0.5
STEP_S = 0.1
SMOOTH_SAMPLES = 5           # moving average applied inside each window
REACTION_TRIM_S = 0.4        # ignored at the start of every MOVE cue
MIN_MOTION_DEG = 6.0         # gesture windows that never leave neutral are dropped
MAX_GAP_S = 0.25             # longer holes break a window; boards that report ~15 Hz miss samples now and then

# Session protocol (per gesture trial), editable on the Data Collection page
COUNTDOWN_S = 3
PREPARE_S = 4.0              # hold neutral: this is the trial's reference pose
PERFORM_S = 3.0
RETURN_S = 1.0               # stroke back to neutral, never trained on
REST_S = 3.0
DEFAULT_REPS = 9
CHECKPOINT_EVERY_CYCLES = 5  # the session file is rewritten this often while recording

# Live decision
PREDICT_HZ = 20.0
DEFAULT_CONFIDENCE = 0.60
DEFAULT_DEADZONE_DEG = 10.0  # closer to neutral than this is REST
PROBA_SMOOTHING = 0.5        # exponential smoothing weight of the newest window
CONSECUTIVE_TO_SWITCH = 2
