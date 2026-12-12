"""Every setting lives here, so tuning never means hunting through the code.

In: nothing. Out: constants read by the stage modules, grouped by stage.
"""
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
FASTER_WHISPER_MODEL = "large-v3-turbo"                     # the same model for the CPU fallback
TRANSCRIBE_CHUNK_SECONDS = 300  # 5-minute pieces, each cached, so a killed run loses little
CUT_SEARCH_SECONDS = 15         # how far either side of a chunk boundary to look for a quiet moment
CUT_WINDOW_SECONDS = 0.5        # length of audio measured when looking for that quiet moment
SILENCE_LEVEL = 0.003           # audio quieter than this (0 to 1) is silence
SILENCE_HALLUCINATION_SECONDS = 2.0  # mlx-whisper skips text invented over pauses this long
NO_SPEECH_PROBABILITY = 0.6     # above this, together with low confidence, it is not speech
LOW_CONFIDENCE_LOGPROB = -1.0   # average log-probability below this means Whisper was guessing
MAX_COMPRESSION_RATIO = 2.4     # text that compresses better than this is looping
MAX_SENTENCE_SECONDS = 12       # longer sentences are hard to fit, so split at a comma or pause
MIN_SENTENCE_SECONDS = 1.5      # shorter ones sound choppy, so join them to the next sentence
PAUSE_SECONDS = 0.7             # a pause this long also ends a sentence
SPLIT_PAUSE_WEIGHT = 2          # when splitting, how much a pause counts compared with a comma
SPLIT_CENTRE_WEIGHT = 3         # when splitting, how strongly to prefer the middle

# Stage 3: translate
# Best first. Each gets two tries before we move down the list: the newest model
# is often "busy", and the last one is less accurate but almost always answers.
GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
GEMINI_TIMEOUT_SECONDS = 180    # a long batch can take minutes; after this, try again
GEMINI_RETRY_WAITS = [5, 5, 5, 10, 20, 60, 60]  # seconds to wait after each failed try, growing
TRANSLATE_BATCH_LINES = 40      # lines per request; fewer requests stay inside the free limit
CONTEXT_LINES_BEFORE = 5        # earlier lines shown to the translator, for continuity
CONTEXT_LINES_AFTER = 3         # later lines shown, so a sentence is not translated blind
MISSING_LINE_ATTEMPTS = 3       # how many times to ask again for lines the model skipped
BORROWED_PAUSE_SECONDS = 1.0    # how much of the pause after a sentence its English may use
MIN_LINE_CHARS = 12             # smallest budget, so even a tiny slot allows a few words

# Stage 4: speak
VOICES = {"female": "en-US-AvaMultilingualNeural", "male": "en-US-AndrewNeural"}  # shortcuts for --voice
DEFAULT_VOICE = "female"        # chosen by listening to four candidates
SPEECH_REQUESTS_AT_ONCE = 4     # parallel edge-tts requests: faster, without being refused
SPEECH_ATTEMPTS = 5             # tries per clip before giving up
SPEECH_SAMPLE_RATE = 24000      # what edge-tts produces
SPEECH_SILENCE_DB = -50         # quieter than this counts as silence when trimming clips
SPEECH_KEPT_SILENCE_SECONDS = 0.05  # silence left at each end, so words are not clipped
PROGRESS_EVERY_LINES = 10       # how often to print progress while speaking
RATE_SAMPLE_LINES = 30          # lines spoken to measure a voice's global rate
MIN_GLOBAL_RATE = -15           # percent. Slower than this sounds drawn out
MAX_GLOBAL_RATE = 10            # percent. Faster than this sounds rushed
# Read once by each new voice to measure how many characters it speaks per second.
SPEED_TEST_TEXT = (
    "Today I want to show you something that changed how I work. "
    "It is not complicated, and you can try it yourself this afternoon. "
    "First, we look at the problem. Then, step by step, we build a solution. "
    "By the end, you will know exactly why it matters, and what to do next."
)

# Stage 5: fit the timing
MAX_SPEEDUP = 1.3               # hard cap: faster than this is unpleasant to listen to
MAX_DRIFT_SECONDS = 0.5         # a line may start this much later than the original
GAP_SECONDS = 0.05              # breathing space between two lines
MIN_ROOM_SECONDS = 0.1          # floor for a line's room, to avoid dividing by zero
MAX_SLOWDOWN_PERCENT = 10       # most a single short line is slowed
MIN_SLOWDOWN_PERCENT = 12       # a line must be this much shorter than the original to be slowed
MIN_USEFUL_SLOWDOWN_PERCENT = 3  # smaller changes are inaudible, so not worth a new clip
MIN_SPEEDUP = 1.05              # smaller speed-ups are skipped if the drift allowance covers it
SHORTEN_ROUNDS = 3              # how many times to ask for a shorter wording
SHORTEN_MARGIN = 0.9            # ask for 10% less than what would just fit

# Stage 6: final video
FADE_SECONDS = 0.015            # short fade at both ends of every clip, so edges don't click
LOUDNESS_LUFS = -16             # the usual loudness for online video
LOUDNESS_TRUE_PEAK_DB = -1.5    # headroom so compression to AAC does not clip
LOUDNESS_RANGE_LU = 11          # allowed difference between quiet and loud passages
OUTPUT_AUDIO_RATE = 48000       # the usual sample rate for video
OUTPUT_AUDIO_BITRATE = "192k"   # AAC bitrate, plenty for one voice

# Timer
TIMER_SAVE_SECONDS = 2          # how often processing time is saved, so a killed run keeps it
