"""Stage 5: make every line fit its place in the video.

In: the lines with their speech clips. Out: for each line, the audio file to play
and when to play it. A line starts at most 0.5 s late, lines never overlap, and
nothing is sped up more than 1.3x. A short line is re-spoken a little slower (the
remaining pause stays), a long one is sped up, and one that is far too long is
sent back to Gemini for a shorter wording.
"""
from pathlib import Path

from . import config, file_helpers, speak, translate


def fit_lines(voice_dir, lines, voice, video_seconds):
    """Add "place" (when to play it), "audio", "speed" and "drift" to every line."""
    shorten_long_lines(voice_dir, lines, voice, video_seconds)
    slow_short_lines(voice_dir, lines, voice, video_seconds)
    speed_up(lines, video_seconds)
    set_start_times(lines)
    return lines


def plan_timing(lines, video_seconds):
    """Work out when each line would start and how much it must be sped up."""
    previous_end = 0.0
    for i, line in enumerate(lines):
        is_last = i == len(lines) - 1
        next_start = video_seconds if is_last else lines[i + 1]["start"]
        start = max(line["start"], previous_end + config.GAP_SECONDS)
        # "room" ends where the next line should start. If we must, we can run a
        # little into it, because the next line is allowed to start slightly late.
        room = max(next_start - start - config.GAP_SECONDS, config.MIN_ROOM_SECONDS)
        hard_room = room if is_last else room + config.MAX_DRIFT_SECONDS

        speed = min(max(1.0, line["clip_seconds"] / room), config.MAX_SPEEDUP)
        if speed < config.MIN_SPEEDUP and line["clip_seconds"] <= hard_room:
            speed = 1.0  # just over: let it run into the allowed drift, no speed change
        line["planned_start"] = start
        line["room"] = room
        line["hard_room"] = hard_room
        line["speed"] = speed
        line["too_long"] = line["clip_seconds"] / config.MAX_SPEEDUP > hard_room
        previous_end = start + min(line["clip_seconds"] / speed, hard_room)


def shorten_long_lines(voice_dir, lines, voice, video_seconds):
    """Ask Gemini to reword lines that cannot fit even at the fastest speed."""
    # New wordings are saved, so a resumed run does not ask Gemini again.
    saved_file = voice_dir / "shortened.json"
    saved = file_helpers.load_json(saved_file) if saved_file.exists() else {}  # id -> English
    if saved:
        for line in lines:
            if str(line["id"]) in saved:
                line["english"] = saved[str(line["id"])]
                line["shortened"] = True
        speak.speak(voice_dir, lines, voice)

    for _ in range(config.SHORTEN_ROUNDS):
        plan_timing(lines, video_seconds)
        too_long = [line for line in lines if line["too_long"]]
        if not too_long:
            return
        print(f"  {len(too_long)} lines are too long, asking for shorter wording")
        requests = []
        for line in too_long:
            # How much of the current text fits, with a little to spare.
            fraction = line["hard_room"] * config.MAX_SPEEDUP / line["clip_seconds"]
            requests.append({"id": line["id"], "original": line["text"], "english": line["english"],
                             "max_chars": int(len(line["english"]) * fraction * config.SHORTEN_MARGIN)})
        shorter = translate.shorten(voice_dir, requests)
        for line in too_long:
            new = shorter.get(str(line["id"]))
            if new and len(new) < len(line["english"]):
                line["english"] = saved[str(line["id"])] = new
                line["shortened"] = True
        file_helpers.save_json(saved_file, saved)
        speak.speak(voice_dir, lines, voice)


def slow_short_lines(voice_dir, lines, voice, video_seconds):
    """If a line is clearly quicker than the original speech, say it a bit slower.

    The global rate already evens most lines out, so only lines at least
    MIN_SLOWDOWN_PERCENT shorter than the original are touched, by at most
    MAX_SLOWDOWN_PERCENT. A line is never slowed below the slowest global rate,
    because a voice that drags on some lines and not others sounds odd. Whatever
    gap is left stays as a pause.
    """
    plan_timing(lines, video_seconds)
    for line in lines:
        original = line["end"] - line["start"]
        shorter_by = round((1 - line["clip_seconds"] / original) * 100)
        if shorter_by < config.MIN_SLOWDOWN_PERCENT:
            continue
        headroom = line.get("rate_percent", 0) - config.MIN_GLOBAL_RATE
        extra = min(shorter_by, config.MAX_SLOWDOWN_PERCENT, headroom)
        if extra >= config.MIN_USEFUL_SLOWDOWN_PERCENT and line["clip_seconds"] / (1 - extra / 100) <= line["room"]:
            line["rate_percent"] = line.get("rate_percent", 0) - extra
            line["slowed"] = True
    speak.speak(voice_dir, lines, voice)


def speed_up(lines, video_seconds):
    """Speed up long clips with ffmpeg's atempo, which keeps the pitch the same."""
    plan_timing(lines, video_seconds)
    for line in lines:
        line["speed"] = round(line["speed"], 3)
        line["audio"] = line["clip"]
        if line["speed"] > 1:
            clip = Path(line["clip"])
            faster = clip.with_name(f"{clip.stem}_x{line['speed']:.3f}.wav")
            if not faster.exists():
                file_helpers.run_ffmpeg(["-i", clip, "-af", f"atempo={line['speed']}"], faster)
            line["audio"] = str(faster)


def set_start_times(lines):
    """Final start times, from the real length of each finished clip.

    A line starts at its original time, or just after the previous one ends if
    that is later. So two lines can never overlap.
    """
    previous_end = 0.0
    for line in lines:
        line["place"] = max(line["start"], previous_end + config.GAP_SECONDS)
        line["drift"] = line["place"] - line["start"]
        line["audio_seconds"] = file_helpers.duration(line["audio"])
        previous_end = line["place"] + line["audio_seconds"]
