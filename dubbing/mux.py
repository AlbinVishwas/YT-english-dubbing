"""Stage 6: build the English audio track and put it into the video.

In: the placed clips and the source video. Out: the final MP4, with the picture
copied untouched, the original sound replaced, and the loudness normalised.
"""
import json
import subprocess
import wave

import numpy as np

from . import config, file_helpers


def make_video(voice_dir, video, lines, output):
    """Write `output`: the original picture with the English audio instead of the old."""
    # What the finished video should contain. If it matches last time, skip.
    recipe = {"clips": [[line["audio"], round(line["place"], 3)] for line in lines],
              "fade": config.FADE_SECONDS, "loudness": config.LOUDNESS_LUFS}
    recipe_file = voice_dir / "mixed.json"
    if output.exists() and recipe_file.exists() and file_helpers.load_json(recipe_file) == recipe:
        print("  video already made")
        return

    print("  building the audio track")
    track = voice_dir / "dub.wav"
    build_track(lines, file_helpers.duration(video), track)

    print("  setting the loudness and writing the video")
    file_helpers.run_ffmpeg([
        "-i", video, "-i", track,
        "-map", "0:v:0", "-map", "1:a:0",  # picture from the video, sound only from our track
        "-c:v", "copy",                    # copy the picture, no re-encoding
        "-af", loudness_filter(track), "-ar", config.OUTPUT_AUDIO_RATE, "-c:a", "aac", "-b:a", config.OUTPUT_AUDIO_BITRATE,
        "-movflags", "+faststart",
    ], output)
    file_helpers.save_json(recipe_file, recipe)


def build_track(lines, seconds, path):
    """A silent track as long as the video, with each clip copied in at its time.

    Doing this with numpy is simple and works for thousands of clips, where one
    ffmpeg command with thousands of inputs would not.
    """
    rate = config.SPEECH_SAMPLE_RATE
    track = np.zeros(int(seconds * rate), dtype=np.int16)
    for line in lines:
        with wave.open(line["audio"]) as f:
            clip = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
        first = int(line["place"] * rate)
        space = max(len(track) - first, 0)
        if len(clip) > space + rate // 4:
            print(f"  warning: line {line['id'] + 1} runs past the end of the video")
        clip = fade_edges(clip[:space])
        track[first:first + len(clip)] = clip

    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(track.tobytes())


def fade_edges(clip):
    """Ramp the first and last few milliseconds, so a clip never starts or stops with a click."""
    length = min(int(config.FADE_SECONDS * config.SPEECH_SAMPLE_RATE), len(clip) // 2)
    if length == 0:
        return clip
    ramp = np.linspace(0, 1, length, endpoint=False)
    faded = clip.astype(np.float32)
    faded[:length] *= ramp
    faded[-length:] *= ramp[::-1]
    return faded.astype(np.int16)


def loudness_filter(path):
    """ffmpeg's loudnorm works best in two passes: measure first, then adjust."""
    target = (f"loudnorm=I={config.LOUDNESS_LUFS}:TP={config.LOUDNESS_TRUE_PEAK_DB}"
              f":LRA={config.LOUDNESS_RANGE_LU}")
    command = ["ffmpeg", "-hide_banner", "-i", str(path),
               "-af", f"{target}:print_format=json", "-f", "null", "-"]
    log = subprocess.run(command, check=True, capture_output=True, text=True).stderr
    found = json.loads(log[log.rindex("{"):log.rindex("}") + 1])
    return (f"{target}:linear=true"
            f":measured_I={found['input_i']}:measured_TP={found['input_tp']}"
            f":measured_LRA={found['input_lra']}:measured_thresh={found['input_thresh']}"
            f":offset={found['target_offset']}")
