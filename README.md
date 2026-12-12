# YouTube video dubbing into English

Give it a YouTube link (or a local video) in any language and it produces an MP4 with natural English speech over the original, untouched picture. It uses only free tools, keeps each line close to its original timing, and resumes where it stopped if a run is interrupted.

## How it works

```
YouTube URL or local file
        |
  1. download      yt-dlp              video.mp4 + 16 kHz audio
        |
  2. transcribe    Whisper             sentences with start and end times
        |
  3. translate     Gemini              English lines, each with a length budget
        |
  4. speak         edge-tts            one speech clip per line
        |
  5. fit timing    ffmpeg (+ Gemini)   slow, speed up or shorten lines to fit
        |
  6. mux           numpy + ffmpeg      new audio track, picture copied as is
        |
output/<video>_<voice>.mp4  +  _report.txt
```

The timing rules:

- A line starts at most 0.5 s later than the original.
- Lines never overlap.
- Nothing is sped up more than 1.3x. A line that still does not fit is reworded to be shorter.
- One overall speaking rate is chosen per video, to match the original speaker's pace.

Each stage saves its work in `work/`, so running the same command again continues from where it stopped.

## Setup

You need:

- Python 3.14 (the version this was built and tested with)
- ffmpeg (includes ffprobe)
- Deno, which yt-dlp uses to read YouTube pages
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

On macOS:

```bash
brew install python@3.14 ffmpeg deno
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Then put your key after `GEMINI_API_KEY=` in `.env`.

Transcription uses `mlx-whisper` on the GPU, which runs **only on Apple Silicon**. Elsewhere it falls back to `faster-whisper` on the CPU, which is much slower. The project has only been run on an Apple Silicon Mac. The first run downloads the Whisper model (more than 1 GB).

The transcript is sent to Google (translation) and the English text to Microsoft's speech service (edge-tts), so do not use it on private recordings.

## Usage

```bash
.venv/bin/python dub.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

| Option | What it does |
|---|---|
| `--input FILE` | Dub a local video instead of a URL |
| `--limit-seconds N` | Dub only the first N seconds, for testing (cached separately) |
| `--voice NAME` | `female` (default, Ava Multilingual), `male` (Andrew), or any English edge-tts voice name |
| `--term "ORIGINAL=ENGLISH"` | Lock the translation of a name or term; repeat for more |
| `--clear-cache` | Delete this video's saved files first, for a timed run from scratch |

Example:

```bash
.venv/bin/python dub.py --input talk.mp4 --limit-seconds 120 --voice male --term "zugrunde liegende Daten=underlying data"
```

## Where things go

- `output/<video-id>_<voice>.mp4`: the dubbed video
- `output/<video-id>_<voice>_report.txt`: processing time (counted across resumes), how many lines fit first time, speed-ups, drift, and which model translated which lines
- `work/`: cached downloads, transcripts, translations and clips. Safe to delete.

## Gemini free quota

Models are tried in this order: `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`.

- A busy server or a per-minute limit: wait and retry, then move to the next model.
- A model's daily quota is used up: switch to the next one immediately.
- Every model is used up: the run stops, keeps its progress, and the same command finishes it after the quota resets (midnight Pacific time).

When this was built, the free tier allowed 20 requests a day for each of the first two models and 500 for flash-lite. A two-hour video needs about 30 requests or more, so long videos can end up partly on flash-lite. The report shows which model did what.

## Results

The two assignment videos, German to English, with the default voice on an Apple M5 Mac:

| | 30-minute run | 2-hour run |
|---|---|---|
| Source | [HX-1VZqVvZw](https://www.youtube.com/watch?v=HX-1VZqVvZw) | [CZdUMLoA8sY](https://www.youtube.com/watch?v=CZdUMLoA8sY) |
| Video length | 28:44 | 1:55:24 |
| Processing time | 10:13 | 46:46 |
| Lines (all fit first time) | 242 | 1111 |
| Sped up (largest 1.30x) | 11 | 187 |
| Worst drift | 0.36 s | 0.50 s |
| Overlapping lines | 0 | 0 |
| Translated by | flash-lite | 3.8, 3.6, then flash-lite |

## Known limits

- **One voice for every speaker.** Dialogues and interviews are all read by the same voice.
- **Flash-lite is weaker.** Its lines run long more often: on the 2-hour video, 29% of them needed a speed-up, against 8 to 15% for the other two models.
- **Some lines end early.** English is often shorter than the original, and the voice is never slowed by more than 15%, so a pause remains.
- **Saved translations are reused.** After editing the translation prompt, run with `--clear-cache`.
- No voice cloning and no background sound separation: the original audio is replaced entirely.

## Project layout

| File | What it does |
|---|---|
| `dub.py` | Entry point: reads the options and runs the six stages |
| `dubbing/__init__.py` | Marks `dubbing/` as a package |
| `dubbing/config.py` | Every setting and limit, with the reason for each |
| `dubbing/download.py` | Stage 1: download the video and extract its audio |
| `dubbing/transcribe.py` | Stage 2: speech to timed sentences |
| `dubbing/translate.py` | Stage 3: translate with Gemini, within a length budget |
| `dubbing/speak.py` | Stage 4: make a speech clip per line |
| `dubbing/fit_timing.py` | Stage 5: make every line fit its place |
| `dubbing/mux.py` | Stage 6: build the audio track and write the MP4 |
| `dubbing/report.py` | Processing timer and the summary report |
| `dubbing/file_helpers.py` | Safe JSON and ffmpeg helpers |
| `requirements.txt` | Pinned Python packages |
| `.env.example` | Template for `.env` |
