"""Stage 3: translate each sentence into English that fits its time slot.

In: the sentences and the voice's speed in characters per second. Out: the same
sentences with an English line and a character budget, saved per voice. Gemini
first reads the whole transcript for names and tone, then translates in batches.
"""
import functools
import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from . import config, file_helpers


# The shapes we ask Gemini to reply in.
class Term(BaseModel):
    """A name or technical term and its one English form."""
    original: str
    english: str


class Guide(BaseModel):
    """Notes on the whole video for the translator."""
    summary: str
    tone: str
    terms: list[Term]


class Line(BaseModel):
    """One translated line."""
    id: int
    english: str


GUIDE_PROMPT = """Below is the automatic transcript of a video (language code: {language}).
It is going to be dubbed into English. Write notes for the translator:
- summary: what the video is about, in two sentences.
- tone: how the speaker talks (formal or casual, calm or excited, and so on).
- terms: every name, brand and recurring technical term, with the one English form to use.

Transcript:
{text}"""

TRANSLATE_PROMPT = """You are translating a video from language "{language}" into English for dubbing.
Your lines will be read aloud by a voice, so translate for the ear, not for the page.

About the video: {summary}
Speaker's tone: {tone}
Always translate these the same way:
{terms}

Rules:
- Translate the meaning, not word for word. Keep the speaker's tone and energy.
- Sound like a presenter talking to an audience: use contractions (it's, you'll, don't),
  everyday words, and short sentences. Split a long German-style sentence in two
  rather than stacking clauses. Avoid stiff written phrases ("furthermore",
  "in order to", "it is"), passive voice, brackets and semicolons.
- Write numbers, units and symbols the way they are spoken.
- Each line has max_chars, because it must be spoken in the same time as the original.
  Stay within it by phrasing things more briefly, without losing the point or the key terms.
- Return exactly one English line for every id. Do not merge lines or move words between them.
- The transcript was made by software, so silently fix obvious mishearings.

Lines just before (for context, do not translate):
{before}

Translate these:
{lines}

Lines just after (for context, do not translate):
{after}"""


SHORTEN_PROMPT = """These English dubbing lines take too long to say.
Rewrite each one in at most max_chars characters. Keep the main point, the tone and
any names, and cut filler. Keep it natural spoken English, with contractions.
"original" is the sentence in the source language.

{lines}"""


# Files that were worked out from the translation. If the translation is redone,
# they are out of date and must go too.
DEPENDS_ON_TRANSLATION = ["translation.json", "translation_progress.json",
                          "translation_models.json", "shortened.json", "rate.json"]


def forget_if_terms_changed(voice_dir, extra_terms):
    """A changed --term list means the saved translation no longer follows the rules."""
    terms_file = voice_dir / "extra_terms.json"
    before = file_helpers.load_json(terms_file) if terms_file.exists() else {}
    if before == extra_terms:
        return
    if (voice_dir / "translation_progress.json").exists():
        print("  your --term list changed, translating again")
    for name in DEPENDS_ON_TRANSLATION:
        (voice_dir / name).unlink(missing_ok=True)
    file_helpers.save_json(terms_file, extra_terms)


def translate(job_dir, voice_dir, transcript, chars_per_second, extra_terms=None):
    """Return the sentences, each with "english", "max_chars" and "slot" added.

    The translation is saved per voice, because a faster voice fits more words.
    extra_terms ({original: English}) are added to the key terms Gemini must follow.
    """
    extra_terms = extra_terms or {}
    forget_if_terms_changed(voice_dir, extra_terms)
    result_file = voice_dir / "translation.json"
    if result_file.exists():
        print("  already translated")
        return file_helpers.load_json(result_file)

    sentences = add_budgets(transcript["sentences"], chars_per_second)
    language = transcript["language"]
    guide = make_guide(job_dir, sentences, language)
    # Your own terms come first, and replace a term Gemini chose for the same word.
    guide["terms"] = [{"original": o, "english": e} for o, e in extra_terms.items()] + [
        t for t in guide["terms"] if t["original"] not in extra_terms]

    # Saved after every batch, so a killed run only repeats the batch it was on.
    progress_file = voice_dir / "translation_progress.json"
    done = file_helpers.load_json(progress_file) if progress_file.exists() else {}  # id -> English
    models_file = voice_dir / "translation_models.json"  # which model did which lines
    models = file_helpers.load_json(models_file) if models_file.exists() else {}
    todo = [s for s in sentences if str(s["id"]) not in done]
    for start in range(0, len(todo), config.TRANSLATE_BATCH_LINES):
        batch = todo[start:start + config.TRANSLATE_BATCH_LINES]
        label = f"{len(done) + 1} to {len(done) + len(batch)}"
        print(f"  translating lines {label} of {len(sentences)}")
        english, used = translate_batch(batch, sentences, done, guide, language)
        print(f"  lines {label} translated by {', '.join(used)}")
        done.update(english)
        models[f"lines {label}"] = used
        file_helpers.save_json(models_file, models)
        file_helpers.save_json(progress_file, done)

    for sentence in sentences:
        sentence["english"] = done[str(sentence["id"])]
    file_helpers.save_json(result_file, sentences)
    return sentences


def add_budgets(sentences, chars_per_second):
    """Work out how many characters of English fit in each line's time slot.

    The slot runs until the next line starts, but we borrow at most one second of
    the pause after a sentence.
    """
    result = []
    for i, sentence in enumerate(sentences):
        length = sentence["end"] - sentence["start"]
        slot = length + config.BORROWED_PAUSE_SECONDS
        if i + 1 < len(sentences):
            slot = min(slot, sentences[i + 1]["start"] - sentence["start"])
        result.append({**sentence, "slot": round(slot, 2),
                       "max_chars": max(config.MIN_LINE_CHARS, int(slot * chars_per_second))})
    return result


def make_guide(job_dir, sentences, language):
    """One look at the whole transcript first, so names and tone stay consistent."""
    guide_file = job_dir / "guide.json"
    if guide_file.exists():
        return file_helpers.load_json(guide_file)
    print("  reading the whole transcript for names and tone")
    text = " ".join(s["text"] for s in sentences)
    reply, _ = ask_gemini(GUIDE_PROMPT.format(language=language, text=text), Guide)
    guide = reply.model_dump()
    file_helpers.save_json(guide_file, guide)
    return guide


def translate_batch(batch, sentences, done, guide, language):
    """Translate one batch. Returns ({id: English}, [models used])."""
    first, last = batch[0]["id"], batch[-1]["id"]
    before = [f'{s["text"]}  ->  {done.get(str(s["id"]), "")}'
              for s in sentences[max(0, first - config.CONTEXT_LINES_BEFORE):first]]
    after = [s["text"] for s in sentences[last + 1:last + 1 + config.CONTEXT_LINES_AFTER]]
    terms = [f'{t["original"]} = {t["english"]}' for t in guide["terms"]]

    result, used = {}, []
    for _ in range(config.MISSING_LINE_ATTEMPTS):
        missing = [{"id": s["id"], "max_chars": s["max_chars"], "text": s["text"]}
                   for s in batch if str(s["id"]) not in result]
        if not missing:
            break
        prompt = TRANSLATE_PROMPT.format(
            language=language, summary=guide["summary"], tone=guide["tone"],
            terms="\n".join(terms) or "(none)",
            before="\n".join(before) or "(start of video)",
            lines=json.dumps(missing, ensure_ascii=False, indent=1),
            after="\n".join(after) or "(end of video)")
        wanted = {line["id"] for line in missing}
        reply, model = ask_gemini(prompt, list[Line])
        if model not in used:
            used.append(model)
        for line in reply:
            if line.id in wanted and line.english.strip():
                result[str(line.id)] = line.english.strip()
    if len(result) < len(batch):
        raise SystemExit("Gemini kept skipping lines. Run the same command again to retry.")
    return result, used


def shorten(voice_dir, requests):
    """Ask for shorter wordings. Returns {id: English}."""
    models_file = voice_dir / "translation_models.json"
    result = {}
    for start in range(0, len(requests), config.TRANSLATE_BATCH_LINES):
        batch = requests[start:start + config.TRANSLATE_BATCH_LINES]
        text = json.dumps(batch, ensure_ascii=False, indent=1)
        reply, model = ask_gemini(SHORTEN_PROMPT.format(lines=text), list[Line])
        result.update({str(line.id): line.english.strip() for line in reply})

        models = file_helpers.load_json(models_file) if models_file.exists() else {}
        ids = ", ".join(str(r["id"] + 1) for r in batch)
        models[f"shortening line {ids}"] = [model]
        file_helpers.save_json(models_file, models)
    return result


@functools.cache
def client():
    """The Gemini client, created once from the key in .env."""
    load_dotenv(config.PROJECT_DIR / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is missing. Put it in the .env file.")
    timeout = types.HttpOptions(timeout=config.GEMINI_TIMEOUT_SECONDS * 1000)  # milliseconds
    return genai.Client(api_key=key, http_options=timeout)


# Models whose free requests for today are used up. No point asking them again.
used_up = set()


def ask_gemini(prompt, shape):
    """Return (data in the given shape, name of the model that answered).

    Two kinds of limit need different handling. "Too many requests this minute"
    or "server busy" passes if we wait. "No requests left today" does not, so we
    drop that model and move straight to the next one.
    """
    attempt = 0  # failures that were worth retrying
    while True:
        available = [m for m in config.GEMINI_MODELS if m not in used_up]
        if not available:
            raise SystemExit("Today's free Gemini quota is used up on every model. "
                             "Finished work is saved; run the same command tomorrow.")
        model = available[min(attempt // 2, len(available) - 1)]
        try:
            response = client().models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", response_schema=shape),
            )
            if response.parsed is not None:
                return response.parsed, model
            problem = "the reply was not the JSON we asked for"
        except errors.ClientError as error:
            if error.code != 429:  # a bad key or bad request will not fix itself
                raise SystemExit(f"Gemini refused the request: {error.code} {error.message}")
            if "PerDay" in str(error.details):  # Google names the limit that was hit
                print(f"  {model}: today's free quota is used up, switching model")
                used_up.add(model)
                continue
            problem = "too many requests per minute"
        except Exception as error:  # server busy, timeout, network drop
            problem = type(error).__name__
        if attempt == len(config.GEMINI_RETRY_WAITS):
            raise SystemExit(f"Gemini keeps failing ({problem}). Finished work is saved; "
                             "run the same command again later.")
        wait = config.GEMINI_RETRY_WAITS[attempt]
        print(f"  {model}: {problem}, trying again in {wait} s")
        time.sleep(wait)
        attempt += 1
