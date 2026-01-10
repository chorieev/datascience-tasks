# ================= CONFIG =================
# Rationale for 16 kHz:
# - Standard for speech/STT pipelines (good tradeoff between quality and compute)
# - Captures speech-relevant band while reducing storage/compute vs 44.1/48 kHz

TARGET_SR = 16000

# Segment length targets (seconds)
MIN_SEG_SEC = 3.0
MAX_SEG_SEC = 20.0

# VAD settings
VAD_AGGRESSIVENESS = 2          # 0-3 (higher = more aggressive filtering)
VAD_FRAME_MS = 30               # must be 10, 20, or 30 for WebRTC VAD

# Librosa fallback split (silence trimming) if VAD yields nothing
LIBROSA_TOP_DB = 20

# Quality filter (RMS gate)
# RMS threshold on normalized [-1, 1] scale
RMS_THRESHOLD = 0.0003

# SNR estimate settings
SNR_FRAME_MS = 20

# Default output names (CLI can override)
DEFAULT_OUTPUT_DIR = "processed_audio"
DEFAULT_META_FILE = "metadata.csv"
