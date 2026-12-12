"""Every setting lives here, so tuning never means hunting through the code."""
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent  # the repo root, one level above this package
WORK_DIR = PROJECT_DIR / "work"      # cached files, safe to delete
OUTPUT_DIR = PROJECT_DIR / "output"  # finished dubs

# Stage 1: download
# Prefer H.264 video + AAC audio (plays everywhere, and we can copy it into the
# final MP4 without re-encoding). Fall back to whatever YouTube offers.
YOUTUBE_FORMAT = "bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/bv*[height<=1080]+ba/b"
WHISPER_SAMPLE_RATE = 16000  # Whisper works on 16 kHz mono audio

# Stage 2: transcribe
MLX_WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"  # runs on the Apple GPU
FASTER_WHISPER_MODEL = "large-v3-turbo"                     # CPU fallback
TRANSCRIBE_CHUNK_SECONDS = 300  # transcribe in 5-minute pieces, each one cached
SILENCE_LEVEL = 0.003           # audio quieter than this (0 to 1) is silence
MAX_SENTENCE_SECONDS = 12       # longer sentences are split at a comma or pause
MIN_SENTENCE_SECONDS = 1.5      # shorter ones are joined to the next sentence
PAUSE_SECONDS = 0.7             # a pause this long also ends a sentence

# Stage 3: translate
# Best first. Each gets two tries before we move down the list: the newest model
# is often "busy", and the last one is less accurate but almost always answers.
GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
GEMINI_TIMEOUT_SECONDS = 180
GEMINI_RETRY_WAITS = [5, 5, 5, 10, 20, 60, 60]  # seconds to wait after each failed try
TRANSLATE_BATCH_LINES = 40  # lines per request; fewer requests stay inside the free limit
CONTEXT_LINES_BEFORE = 5
CONTEXT_LINES_AFTER = 3

# Stage 4: speak
VOICES = {"female": "en-US-AvaMultilingualNeural", "male": "en-US-AndrewNeural"}  # shortcuts for --voice
DEFAULT_VOICE = "female"  # chosen by listening to four candidates
SPEECH_REQUESTS_AT_ONCE = 4
SPEECH_ATTEMPTS = 5
SPEECH_SAMPLE_RATE = 24000  # what edge-tts produces
RATE_SAMPLE_LINES = 30      # lines spoken to measure a voice's global rate
MIN_GLOBAL_RATE = -15       # percent. Slower than this sounds drawn out
MAX_GLOBAL_RATE = 10        # percent. Faster than this sounds rushed
# Read once by each new voice to measure how many characters it speaks per second.
SPEED_TEST_TEXT = (
    "Today I want to show you something that changed how I work. "
    "It is not complicated, and you can try it yourself this afternoon. "
    "First, we look at the problem. Then, step by step, we build a solution. "
    "By the end, you will know exactly why it matters, and what to do next."
)

# Stage 5: fit
MAX_SPEEDUP = 1.3
MAX_DRIFT_SECONDS = 0.5    # a line may start this much later than the original
GAP_SECONDS = 0.05         # breathing space between two lines
MAX_SLOWDOWN_PERCENT = 10
MIN_SLOWDOWN_PERCENT = 12  # a line must be this much shorter than the original to be slowed
MIN_SPEEDUP = 1.05         # smaller speed-ups are skipped if the drift allowance covers it
SHORTEN_ROUNDS = 3         # how many times to ask for a shorter wording

# Stage 6: final video
FADE_SECONDS = 0.015       # short fade at both ends of every clip, so edges don't click
LOUDNESS_LUFS = -16        # the usual loudness for online video
