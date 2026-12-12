"""Small file and ffmpeg helpers shared by the stages.

In: data or ffmpeg arguments. Out: files written all or nothing, so a killed run
never leaves a half-written file that a resume would trust.
"""
import json
import subprocess
from pathlib import Path


def save_json(path, data):
    """Write JSON all or nothing, for the same reason as run_ffmpeg below."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)


def load_json(path):
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_ffmpeg(args, output):
    """Run ffmpeg and write `output`, all or nothing.

    ffmpeg writes to a temporary name that is renamed only on success. If the run
    is killed halfway, there is no broken file that a resume would mistake for a
    finished one.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f"{output.stem}.part{output.suffix}")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args), str(temp)]
    subprocess.run(command, check=True)
    temp.replace(output)


def duration(path):
    """Length of an audio or video file in seconds."""
    command = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    return float(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
