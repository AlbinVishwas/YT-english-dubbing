"""Stage 2: turn speech into text with timestamps, grouped into sentences.

In: the 16 kHz WAV. Out: the detected language and a list of sentences, each with
start, end and text, saved as sentences.json. Audio is processed in chunks, and
text invented over silence or music is dropped.
"""
import wave

import numpy as np

from . import config, file_helpers

SENTENCE_ENDINGS = (".", "!", "?", "…", "。", "！", "？", "।")
CLAUSE_ENDINGS = (",", ";", ":", "，", "、")


def transcribe(job_dir, audio_path):
    """Return {"language": ..., "sentences": [{id, start, end, text}, ...]}."""
    result_file = job_dir / "sentences.json"
    if result_file.exists():
        print("  already transcribed")
        return file_helpers.load_json(result_file)

    samples = load_audio(audio_path)
    chunks = split_at_quiet_points(samples)
    language = None  # detected on the first chunk, then reused
    words = []
    for number, (first, last) in enumerate(chunks, start=1):
        cache = job_dir / "transcript" / f"chunk{number:03}.json"
        if cache.exists():
            chunk = file_helpers.load_json(cache)
        else:
            print(f"  transcribing part {number} of {len(chunks)}")
            chunk = run_whisper(samples[first:last], language)
            file_helpers.save_json(cache, chunk)
        language = language or chunk["language"]

        offset = first / config.WHISPER_SAMPLE_RATE
        for segment in remove_invented_text(chunk["segments"], samples[first:last]):
            for word in segment["words"]:
                words.append({"word": word["word"],
                              "start": word["start"] + offset,
                              "end": word["end"] + offset})

    sentences = [
        {"id": i,
         "start": round(group[0]["start"], 2),
         "end": round(group[-1]["end"], 2),
         "text": "".join(w["word"] for w in group).strip()}
        for i, group in enumerate(group_into_sentences(words))
    ]
    result = {"language": language, "sentences": sentences}
    file_helpers.save_json(result_file, result)
    return result


# --- audio ---

def load_audio(path):
    """Read our 16 kHz mono WAV as numbers between -1 and 1."""
    with wave.open(str(path)) as f:
        data = f.readframes(f.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768


def loudness(samples):
    """Root-mean-square level of the samples, from 0 (silent) to 1."""
    return float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0


def split_at_quiet_points(samples):
    """Cut long audio into chunks, moving each cut to a quiet moment nearby.

    Returns a list of (first_sample, last_sample). Cutting in a pause means no
    word gets chopped in half.
    """
    rate = config.WHISPER_SAMPLE_RATE
    size = config.TRANSCRIBE_CHUNK_SECONDS * rate
    search = min(config.CUT_SEARCH_SECONDS * rate, size // 2)  # look this far either side of the cut
    window = int(rate * config.CUT_WINDOW_SECONDS)
    cuts = [0]
    while len(samples) - cuts[-1] > size + search:
        target = cuts[-1] + size
        quietest = min(range(target - search, target + search, window),
                       key=lambda start: loudness(samples[start:start + window]))
        cuts.append(quietest + window // 2)
    cuts.append(len(samples))
    return list(zip(cuts, cuts[1:]))


# --- Whisper ---

def run_whisper(samples, language):
    """Use the Apple GPU if possible, otherwise faster-whisper on the CPU."""
    try:
        return run_mlx_whisper(samples, language)
    except (ImportError, RuntimeError) as error:
        print(f"  mlx-whisper unavailable ({error}), using faster-whisper")
        return run_faster_whisper(samples, language)


def run_mlx_whisper(samples, language):
    """Transcribe one chunk on the Apple GPU."""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        samples,
        path_or_hf_repo=config.MLX_WHISPER_MODEL,
        language=language,
        word_timestamps=True,
        # These two reduce invented and looping text.
        condition_on_previous_text=False,
        hallucination_silence_threshold=config.SILENCE_HALLUCINATION_SECONDS,
    )
    segments = [make_segment(s["text"], s["no_speech_prob"], s["avg_logprob"],
                             s["compression_ratio"],
                             [(w["word"], w["start"], w["end"]) for w in s.get("words", [])])
                for s in result["segments"]]
    return {"language": result["language"], "segments": segments}


def run_faster_whisper(samples, language):
    """Transcribe one chunk on the CPU."""
    from faster_whisper import WhisperModel

    model = WhisperModel(config.FASTER_WHISPER_MODEL, compute_type="int8")
    found, info = model.transcribe(samples, language=language, word_timestamps=True,
                                   condition_on_previous_text=False, vad_filter=True)
    segments = [make_segment(s.text, s.no_speech_prob, s.avg_logprob, s.compression_ratio,
                             [(w.word, w.start, w.end) for w in s.words])
                for s in found]
    return {"language": info.language, "segments": segments}


def make_segment(text, no_speech_prob, avg_logprob, compression_ratio, words):
    """One shape for both libraries, with plain floats so it can be saved as JSON."""
    return {"text": text.strip(),
            "no_speech_prob": float(no_speech_prob),
            "avg_logprob": float(avg_logprob),
            "compression_ratio": float(compression_ratio),
            "words": [{"word": w, "start": float(a), "end": float(b)} for w, a, b in words]}


def remove_invented_text(segments, samples):
    """Whisper sometimes makes up text over silence or music, or gets stuck repeating."""
    rate = config.WHISPER_SAMPLE_RATE
    kept = []
    for segment in segments:
        if not segment["words"]:
            continue
        start, end = segment["words"][0]["start"], segment["words"][-1]["end"]
        reason = None
        if loudness(samples[int(start * rate):int(end * rate)]) < config.SILENCE_LEVEL:
            reason = "the audio there is silent"
        elif (segment["no_speech_prob"] > config.NO_SPEECH_PROBABILITY
              and segment["avg_logprob"] < config.LOW_CONFIDENCE_LOGPROB):
            reason = "probably not speech"
        elif segment["compression_ratio"] > config.MAX_COMPRESSION_RATIO:
            reason = "same words looping"
        elif [s["text"] for s in kept[-2:]] == [segment["text"]] * 2:
            reason = "third identical line in a row"

        if reason:
            print(f"  dropped {segment['text'][:50]!r}: {reason}")
        else:
            kept.append(segment)
    return kept


# --- sentences ---

def group_into_sentences(words):
    """Group words into sentences, so the translator sees complete thoughts.

    A sentence ends at punctuation or a long pause. Returns a list of word lists.
    """
    groups, current = [], []
    for i, word in enumerate(words):
        current.append(word)
        is_last = i == len(words) - 1
        if (is_last
                or word["word"].strip().endswith(SENTENCE_ENDINGS)
                or words[i + 1]["start"] - word["end"] > config.PAUSE_SECONDS):
            groups.extend(split_long(current))
            current = []
    return join_short(groups)


def sentence_length(words):
    """Seconds from the first word's start to the last word's end."""
    return words[-1]["end"] - words[0]["start"]


def split_long(words):
    """Split a too-long sentence, preferring a comma or pause near the middle."""
    if len(words) < 2 or sentence_length(words) <= config.MAX_SENTENCE_SECONDS:
        return [words]
    middle = words[0]["start"] + sentence_length(words) / 2

    def score(i):
        before = words[i - 1]
        comma = before["word"].strip().endswith(CLAUSE_ENDINGS)
        pause = words[i]["start"] - before["end"]
        off_centre = abs(before["end"] - middle) / sentence_length(words)
        return comma + config.SPLIT_PAUSE_WEIGHT * pause - config.SPLIT_CENTRE_WEIGHT * off_centre

    cut = max(range(1, len(words)), key=score)
    return split_long(words[:cut]) + split_long(words[cut:])


def join_short(groups):
    """Join a very short sentence ("Hello.") to the next one if they are close."""
    joined = []
    for group in groups:
        if (joined
                and sentence_length(joined[-1]) < config.MIN_SENTENCE_SECONDS
                and group[0]["start"] - joined[-1][-1]["end"] <= config.PAUSE_SECONDS
                and group[-1]["end"] - joined[-1][0]["start"] <= config.MAX_SENTENCE_SECONDS):
            joined[-1] = joined[-1] + group
        else:
            joined.append(group)
    return joined
