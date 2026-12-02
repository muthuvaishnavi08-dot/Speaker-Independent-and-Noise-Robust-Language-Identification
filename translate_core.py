"""Speech -> text in the spoken language -> English text.

Used after the language has been identified. Whisper writes down what was said
(in the detected language), then the text is translated to English either with
Google Translate (online, usually the most natural) or with Whisper's own
translation mode (fully offline).
"""
from __future__ import annotations

import re
import time

import numpy as np

SR = 16_000

# English language name (lowercase) -> ISO code used by Whisper and Google Translate
CODES = {"hindi": "hi", "kannada": "kn", "malayalam": "ml", "tamil": "ta", "telugu": "te"}
NAMES = {v: k for k, v in CODES.items()}

WHISPER_MODELS = {
    "Small (fast, about 1 GB, lowest accuracy)": "openai/whisper-small",
    "Medium (recommended, about 3 GB)": "openai/whisper-medium",
    "Large v3 (best, about 3 GB, slow on CPU)": "openai/whisper-large-v3",
}


class TranslateError(Exception):
    """Raised with a message that is safe to show to the user."""


def load_whisper(model_id: str) -> dict:
    try:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        processor = WhisperProcessor.from_pretrained(model_id)
        model = WhisperForConditionalGeneration.from_pretrained(model_id)
    except Exception as e:  # wrong id, no internet, missing package ...
        raise TranslateError(f"Could not load the speech-to-text model '{model_id}': {e}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.half()
    model.eval().to(device)
    return {"torch": torch, "processor": processor, "model": model, "device": device}


def _windows(audio: np.ndarray, seconds: int = 28) -> list:
    size = seconds * SR
    parts = [audio[i:i + size] for i in range(0, len(audio), size)]
    return [p for p in parts if len(p) >= SR // 2]


def transcribe(bundle: dict, audio: np.ndarray, language, task: str):
    """Return (text, language_code). task is 'transcribe' or 'translate' (to English)."""
    torch, proc, model, dev = bundle["torch"], bundle["processor"], bundle["model"], bundle["device"]
    texts, code = [], CODES.get(language) if language else None
    for chunk in _windows(audio):
        feats = proc(chunk, sampling_rate=SR, return_tensors="pt").input_features.to(dev, dtype=model.dtype)
        kwargs = {"task": task, "max_new_tokens": 220}
        if language:
            kwargs["language"] = language
        with torch.inference_mode():
            ids = model.generate(input_features=feats, **kwargs)
        if code is None:  # Whisper chose the language: read it from the special token
            raw = proc.batch_decode(ids, skip_special_tokens=False)[0]
            m = re.search(r"<\|([a-z]{2,3})\|>", raw)
            code = m.group(1) if m else None
        texts.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
    return " ".join(t for t in texts if t).strip(), code


def _split_text(text: str, limit: int = 4500) -> list:
    """Split long text on sentence ends so every piece fits Google Translate's limit."""
    pieces, cur = [], ""
    for sentence in re.split(r"(?<=[.!?।])\s+", text):
        if len(cur) + len(sentence) + 1 > limit and cur:
            pieces.append(cur)
            cur = ""
        cur = f"{cur} {sentence}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def google_to_english(text: str, code) -> str:
    from deep_translator import GoogleTranslator
    translator = GoogleTranslator(source=code or "auto", target="en")
    return " ".join(translator.translate(p) or "" for p in _split_text(text)).strip()


def speech_to_english(bundle: dict, audio: np.ndarray, language, engine: str = "google") -> dict:
    """language: lowercase English name such as 'tamil', or None to let Whisper decide."""
    start = time.time()
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < SR // 2:
        raise TranslateError("The recording is too short to transcribe.")
    if float(np.sqrt(np.mean(audio ** 2))) < 1e-4:
        raise TranslateError("The recording is silent, so there is nothing to transcribe.")

    native, code = transcribe(bundle, audio, language, "transcribe")
    result = {"native": native, "english": "", "lang": code, "engine": "", "note": ""}
    if not native:
        result["seconds"] = time.time() - start
        return result

    spoken = language or NAMES.get(code)
    if code == "en":
        result.update(english=native, engine="Already English")
    elif engine == "google":
        try:
            result.update(english=google_to_english(native, code), engine="Google Translate")
        except Exception:
            english, _ = transcribe(bundle, audio, spoken, "translate")
            result.update(english=english, engine="Whisper (offline)",
                          note="Google Translate could not be reached, so Whisper's own translation was used.")
    else:
        english, _ = transcribe(bundle, audio, spoken, "translate")
        result.update(english=english, engine="Whisper (offline)")
    result["seconds"] = time.time() - start
    return result
