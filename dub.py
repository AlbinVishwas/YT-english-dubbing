"""Dub a video into English: the entry point that runs the six stages in order.

In: a YouTube URL or a local video file. Out: an MP4 with English speech and the
original picture, plus a report, both in output/. Every stage saves its work in
work/, so running the same command again resumes where it stopped.

    python dub.py <youtube-url>
    python dub.py --input talk.mp4 --limit-seconds 120
"""
import argparse
import re
import sys

from dubbing import config, download, file_helpers, fit_timing, mux, report, speak, transcribe, translate


def parse_args():
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Dub a video into English.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("url", nargs="?", help="YouTube URL")
    source.add_argument("--input", help="local video file instead of a URL")
    parser.add_argument("--limit-seconds", type=int, help="only dub the first N seconds (for testing)")
    parser.add_argument("--term", action="append", default=[], metavar="ORIGINAL=ENGLISH",
                        help='lock a translation, e.g. --term "zugrunde liegende Daten=underlying data" '
                             "(repeat for more)")
    parser.add_argument("--clear-cache", action="store_true",
                        help="delete this video's saved files first, for a full timed run from scratch")
    parser.add_argument("--voice", default=config.DEFAULT_VOICE,
                        help="English voice: male, female, or an edge-tts name such as "
                             "en-US-AvaMultilingualNeural (run `edge-tts --list-voices`)")
    return parser.parse_args()


def parse_terms(pairs):
    """Turn the --term values into {original: English}."""
    terms = {}
    for pair in pairs:
        original, separator, english = pair.partition("=")
        if not separator or not original.strip() or not english.strip():
            raise SystemExit(f"--term needs the form ORIGINAL=ENGLISH, got {pair!r}")
        terms[original.strip()] = english.strip()
    return terms


def pick_voice(choice):
    """Turn "male", "female" or a full voice name into an English edge-tts voice name."""
    voice = config.VOICES.get(choice, choice)
    if not re.fullmatch(r"en-[A-Z]{2}-\w+Neural", voice):
        raise SystemExit(f"{choice!r} is not an English edge-tts voice. Use male, female, "
                         "or a name like en-US-AvaNeural.")
    return voice


def main():
    """Run all six stages for one video."""
    args = parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # show progress as it happens

    voice = pick_voice(args.voice)
    terms = parse_terms(args.term)
    if args.clear_cache:  # before the timer starts, so deleting is not counted
        download.clear_cache(args.url, args.input, args.limit_seconds)
    job_dir = download.job_folder(args.url, args.input, args.limit_seconds)
    # Translation, clips and timing depend on the voice, so each voice has its own folder.
    voice_dir = job_dir / voice
    stop_timer = report.start_timer(voice_dir)

    print("[1/6] Download")
    video, audio = download.fetch(args.url, args.input, args.limit_seconds)
    video_seconds = file_helpers.duration(video)

    print("[2/6] Transcribe")
    transcript = transcribe.transcribe(job_dir, audio)
    print(f"  language: {transcript['language']}, {len(transcript['sentences'])} sentences")
    if not transcript["sentences"]:
        raise SystemExit("No speech found in this video.")

    print("[3/6] Translate")
    speed = speak.chars_per_second(voice)
    lines = translate.translate(job_dir, voice_dir, transcript, speed, terms)

    print("[4/6] Speak")
    rate = speak.global_rate(voice_dir, lines, voice)
    print(f"  speaking rate for {voice}: {rate:+d}% (matches the original speaker's pace)")
    for line in lines:
        line["rate_percent"] = rate
    lines = speak.speak(voice_dir, lines, voice)

    print("[5/6] Fit the timing")
    lines = fit_timing.fit_lines(voice_dir, lines, voice, video_seconds)

    print("[6/6] Make the video")
    name = f"{job_dir.name}_{voice}"
    output = config.OUTPUT_DIR / f"{name}.mp4"
    mux.make_video(voice_dir, video, lines, output)

    print(f"\nDone: {output}\n")
    report.write_report(config.OUTPUT_DIR / f"{name}_report.txt", voice_dir, lines,
                        video_seconds, stop_timer(), voice, rate)


if __name__ == "__main__":
    main()
