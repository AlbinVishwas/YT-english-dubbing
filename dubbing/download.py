"""Stage 1: get the video, and pull out its audio for transcription.

In: a YouTube URL or a local file, optionally cut to the first N seconds. Out:
the path of the video and of a 16 kHz mono WAV, both cached in work/.
"""
import hashlib
import re
import shutil
from pathlib import Path

import yt_dlp

from . import config, file_helpers


def video_id(url=None, input_path=None):
    """A short name for this video, used to name its cache folder."""
    if url:
        match = re.search(r"(?:v=|youtu\.be/|shorts/|live/)([\w-]{11})", url)
        return match.group(1) if match else hashlib.sha1(url.encode()).hexdigest()[:11]
    # Local file: include size and edit time, so a changed file is not served from cache.
    stat = input_path.stat()
    fingerprint = f"{input_path.resolve()}|{stat.st_size}|{stat.st_mtime}"
    return f"{input_path.stem}-{hashlib.sha1(fingerprint.encode()).hexdigest()[:6]}"


def job_folder(url=None, input_path=None, limit_seconds=None):
    """Where this run keeps its files.

    A --limit-seconds run gets its own folder, so a short test never mixes with
    the cache of a full run.
    """
    if input_path:
        input_path = Path(input_path)
        if not input_path.is_file():
            raise SystemExit(f"No such file: {input_path}")
    name = video_id(url, input_path)
    return config.WORK_DIR / (f"{name}_first{limit_seconds}s" if limit_seconds else name)


def clear_cache(url=None, input_path=None, limit_seconds=None):
    """Delete this video's saved files, and its downloaded copy, so the next run starts cold."""
    shutil.rmtree(job_folder(url, input_path, limit_seconds), ignore_errors=True)
    if url:
        for leftover in (config.WORK_DIR / "downloads").glob(f"{video_id(url)}.*"):
            leftover.unlink()
    print("  cache cleared")


def download_youtube(url, name):
    """Download the video once. yt-dlp itself resumes half-finished downloads."""
    target = config.WORK_DIR / "downloads" / f"{name}.mp4"
    if target.exists():
        print("  already downloaded")
        return target
    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as lookup:
        info = lookup.extract_info(url, download=False)  # same as yt-dlp --simulate
    minutes, seconds = divmod(int(info["duration"]), 60)
    print(f"  {info['title']} ({minutes // 60}:{minutes % 60:02}:{seconds:02})")
    options = {
        "format": config.YOUTUBE_FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": str(target.with_suffix(".%(ext)s")),
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        downloader.download([url])
    return target


def fetch(url=None, input_path=None, limit_seconds=None):
    """Return (video_path, audio_path) for a URL or a local file."""
    job_dir = job_folder(url, input_path, limit_seconds)
    source = Path(input_path) if input_path else download_youtube(url, video_id(url))

    video = source
    if limit_seconds:
        video = job_dir / f"clip{source.suffix}"
        if not video.exists():
            print(f"  cutting the first {limit_seconds} s")
            file_helpers.run_ffmpeg(["-i", source, "-t", limit_seconds, "-c", "copy"], video)

    audio = job_dir / "audio.wav"
    if audio.exists():
        print("  audio already extracted")
    else:
        print("  extracting audio")
        file_helpers.run_ffmpeg(["-i", video, "-vn", "-ac", 1, "-ar", config.WHISPER_SAMPLE_RATE], audio)
    return video, audio
