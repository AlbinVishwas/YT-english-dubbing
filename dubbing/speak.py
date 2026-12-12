"""Stage 4: turn each English line into a speech clip with edge-tts.

In: the English lines and a voice name. Out: one trimmed WAV clip per line, with
its path and length added to the line. Also measures how fast a voice talks and
picks one speaking rate for the whole video.
"""
import asyncio
import hashlib
from pathlib import Path

import edge_tts

from . import config, file_helpers

# edge-tts puts silence before and after the speech, nearly a second at the end.
# Cutting it off means a clip's length is the length of the speech. ffmpeg can
# only trim the start, so we reverse the audio to trim the end.
TRIM_START = (f"silenceremove=start_periods=1:start_threshold={config.SPEECH_SILENCE_DB}dB"
              f":start_silence={config.SPEECH_KEPT_SILENCE_SECONDS}")
TRIM_BOTH_ENDS = f"{TRIM_START},areverse,{TRIM_START},areverse"


def chars_per_second(voice):
    """How fast this voice talks. Measured once per voice, then remembered."""
    speeds_file = config.WORK_DIR / "voice_speeds.json"
    speeds = file_helpers.load_json(speeds_file) if speeds_file.exists() else {}
    if voice not in speeds:
        print(f"  measuring how fast {voice} speaks")
        clip = config.WORK_DIR / "voices" / f"{voice}.wav"
        asyncio.run(synthesize(config.SPEED_TEST_TEXT, voice, clip))
        speeds[voice] = round(len(config.SPEED_TEST_TEXT) / file_helpers.duration(clip), 1)
        file_helpers.save_json(speeds_file, speeds)
    return speeds[voice]


def global_rate(voice_dir, lines, voice):
    """One speaking rate for the whole video, in percent (-12 means 12% slower).

    The voice is tried at its normal rate on a sample of lines and compared with
    how long the original speaker took. Using the median means most lines then
    come out about the right length, so few need a change of their own.
    """
    file = voice_dir / "rate.json"
    if file.exists():
        return file_helpers.load_json(file)["percent"]
    step = max(1, len(lines) // config.RATE_SAMPLE_LINES)
    sample = [dict(line) for line in lines[::step]]
    speak(voice_dir, sample, voice)
    ratios = sorted(line["clip_seconds"] / (line["end"] - line["start"]) for line in sample)
    median = ratios[len(ratios) // 2]
    percent = round(max(config.MIN_GLOBAL_RATE, min(config.MAX_GLOBAL_RATE, (median - 1) * 100)))
    file_helpers.save_json(file, {"percent": percent, "median_ratio": round(median, 2)})
    return percent


def speak(voice_dir, lines, voice):
    """Make a clip for every line. Adds "clip" and "clip_seconds" to each.

    A line may have a "rate_percent" (-10 means 10% slower than the voice's normal).
    """
    for line in lines:
        # Text and rate are part of the file name, so changing either makes a new clip.
        wording = line["english"] + rate_text(line)
        fingerprint = hashlib.sha1(wording.encode()).hexdigest()[:8]
        line["clip"] = str(voice_dir / "clips" / f"{line['id']:04}_{fingerprint}.wav")

    todo = [line for line in lines if not Path(line["clip"]).exists()]
    if todo:
        print(f"  making {len(todo)} clips ({len(lines) - len(todo)} already made)")
        asyncio.run(synthesize_all(todo, voice))

    for line in lines:
        line["clip_seconds"] = round(file_helpers.duration(line["clip"]), 2)
    return lines


def rate_text(line):
    """The line's speaking rate in the form edge-tts expects, such as -12%."""
    return f"{line.get('rate_percent', 0):+d}%"


async def synthesize_all(lines, voice):
    """Request several clips at once, which is much faster on a long video."""
    limit = asyncio.Semaphore(config.SPEECH_REQUESTS_AT_ONCE)
    finished = 0

    async def one(line):
        nonlocal finished
        async with limit:
            await synthesize(line["english"], voice, Path(line["clip"]), rate_text(line))
        finished += 1
        if finished % config.PROGRESS_EVERY_LINES == 0 or finished == len(lines):
            print(f"  spoke {finished} of {len(lines)} lines")

    await asyncio.gather(*(one(line) for line in lines))


async def synthesize(text, voice, output, rate="+0%"):
    """Speak `text` into the WAV file `output`, retrying if the service hiccups."""
    output.parent.mkdir(parents=True, exist_ok=True)
    mp3 = output.with_suffix(".mp3")
    for attempt in range(1, config.SPEECH_ATTEMPTS + 1):
        try:
            await edge_tts.Communicate(text, voice, rate=rate).save(str(mp3))
            break
        except Exception as error:
            if attempt == config.SPEECH_ATTEMPTS:
                raise SystemExit(f"edge-tts keeps failing ({error}). Finished clips are saved; "
                                 "run the same command again later.")
            await asyncio.sleep(2 ** attempt)
    trim = ["-i", mp3, "-af", TRIM_BOTH_ENDS, "-ar", config.SPEECH_SAMPLE_RATE, "-ac", 1]
    await asyncio.to_thread(file_helpers.run_ffmpeg, trim, output)
    mp3.unlink()
