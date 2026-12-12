"""Time the run and write the summary at the end.

In: the finished lines and their timing. Out: a report file in output/ with the
processing time (correct across resumes), fit statistics and the Gemini models used.
"""
import threading
import time

from . import config, file_helpers


def start_timer(voice_dir):
    """Count processing time across runs. Returns a function that stops the clock.

    The total is saved every few seconds, so if a run is killed, the next one
    carries on counting from there. Time while nothing is running is not counted.
    Once a dub is finished, running it again adds nothing.
    """
    file = voice_dir / "time.json"
    record = file_helpers.load_json(file) if file.exists() else {"seconds": 0, "finished": False}
    earlier = record["seconds"]
    started = time.time()
    lock = threading.Lock()

    def save(finished=False):
        with lock:
            if not record["finished"]:
                record.update(seconds=earlier + time.time() - started, finished=finished)
                file_helpers.save_json(file, record)
            return record["seconds"]

    def keep_saving():
        while True:
            save()
            time.sleep(config.TIMER_SAVE_SECONDS)

    threading.Thread(target=keep_saving, daemon=True).start()
    return lambda: save(finished=True)


def write_report(path, voice_dir, lines, video_seconds, processing_seconds, voice, rate):
    """Write the run summary to `path` and print it."""
    shortened = [line for line in lines if line.get("shortened")]
    slowed = [line for line in lines if line.get("slowed")]
    # Lines that finish well before the original speaker did, even at the slowest rate we allow.
    floor_limited = [
        line for line in lines
        if line.get("rate_percent", 0) <= config.MIN_GLOBAL_RATE
        and line["clip_seconds"] <= (line["end"] - line["start"]) * (1 - config.MIN_SLOWDOWN_PERCENT / 100)]
    sped_up = [line for line in lines if line["speed"] > 1]
    overlaps = sum(a["place"] + a["audio_seconds"] > b["place"] for a, b in zip(lines, lines[1:]))
    late = sum(line["drift"] > config.MAX_DRIFT_SECONDS for line in lines)
    fastest = max(line["speed"] for line in lines)
    drift = max(line["drift"] for line in lines)

    unchanged = [line for line in lines if not line.get("slowed") and not line.get("shortened")
                 and line["speed"] == 1]
    rows = [
        ("Voice", f"{voice} ({rate:+d}% overall rate)"),
        ("Video length", format_time(video_seconds)),
        ("Processing time", format_time(processing_seconds)),
        ("Lines", len(lines)),
        ("Fit first time", len(lines) - len(shortened)),
        ("Left unchanged", len(unchanged)),
        ("Slowed down (per line)", len(slowed)),
        ("Sped up", len(sped_up)),
        ("Shortened", len(shortened)),
        ("Shorter than original speech", f"{len(floor_limited)} (even at the slowest allowed rate)"),
        ("Largest speed-up", f"{fastest:.2f}x"),
        ("Worst drift", f"{drift:.2f} s"),
        ("Lines over 0.5 s late", late),
        ("Overlapping lines", overlaps),
    ]
    text = [f"{label + ':':<31}{value}" for label, value in rows] + ["Translated by:"]
    models = file_helpers.load_json(voice_dir / "translation_models.json")
    text += [f"  {batch}: {', '.join(used)}" for batch, used in models.items()]
    report = "\n".join(text)
    path.write_text(report + "\n", encoding="utf-8")
    print(report)


def format_time(seconds):
    """Seconds as h:mm:ss."""
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}"
