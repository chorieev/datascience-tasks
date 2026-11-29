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

# VAD smoothing (in frames of VAD_FRAME_MS)
VAD_PADDING_FRAMES = 10         # 300 ms kept before/after each speech run (avoids clipped words)
VAD_MIN_GAP_FRAMES = 10         # pauses shorter than 300 ms do not split speech

# When a long region is split, move each cut to the quietest point within +/- this many seconds
CUT_SEARCH_SEC = 1.0

# Librosa fallback split (silence trimming) if VAD yields nothing
LIBROSA_TOP_DB = 20

# Quality filter (RMS gate)
# RMS threshold on normalized [-1, 1] scale
RMS_THRESHOLD = 0.0003

# SNR estimate settings
SNR_FRAME_MS = 20

# Audio file extensions accepted when --input is a directory
AUDIO_EXTENSIONS = (".wav", ".mp3", ".m4a", ".flac", ".ogg")

# Default output names (CLI can override)
DEFAULT_OUTPUT_DIR = "dataset/audio"
DEFAULT_META_FILE = "dataset/metadata.csv"
