"""faster-whisper on CTranslate2, and Silero VAD: what the add-on hears with.

faster-whisper imports PyAV (to decode files) and huggingface_hub (to download
models) when it loads, and uses neither here: the host hands over 16 kHz
audio, and models.py downloads the pinned models. Empty stand-ins take their
place, so neither they nor the libraries under them (FFmpeg's among them)
have to ship, and faster-whisper runs on Haiku too. Silero VAD is the ONNX
model faster-whisper ships, run by onnxruntime.
"""

from __future__ import annotations

import sys
import threading
import types
from dataclasses import dataclass

import numpy as np

RATE = 16000

for _name in ('av', 'huggingface_hub'):
    if _name not in sys.modules:
        sys.modules[_name] = types.ModuleType(_name)

# faster-whisper builds tqdm bars even with progress off, and tqdm's default
# lock is a multiprocessing one. On macOS that starts a resource tracker by
# running sys.executable again, which in the frozen add-on is the add-on itself:
# a second copy on the same stdin/stdout. A thread lock is all one process needs.
import tqdm  # noqa: E402

tqdm.tqdm.set_lock(threading.RLock())

from faster_whisper import WhisperModel  # noqa: E402
from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: E402

# Languages Subtitld can ask for; the host only uses the list to offer the engine.
LANGUAGES = [
    'en', 'pt', 'pt-br', 'es', 'fr', 'de', 'it', 'nl', 'ru', 'pl', 'uk', 'tr',
    'ar', 'zh', 'ja', 'ko', 'hi', 'id', 'sv', 'fi', 'da', 'no', 'cs', 'el',
    'he', 'ro', 'hu', 'ca', 'th', 'vi',
]


def whisper_language(tag: str) -> str | None:
    """'pt-BR' -> 'pt'; '' or 'auto' -> None (Whisper tells)."""
    primary = (tag or '').strip().replace('_', '-').split('-')[0].lower()
    if primary in ('', 'auto', 'und'):
        return None
    return {'iw': 'he', 'nb': 'no', 'nn': 'no'}.get(primary, primary)


@dataclass(frozen=True)
class Settings:
    model: str
    device: str = 'auto'          # auto | cpu | cuda
    compute_type: str = 'default'


# Haiku's CTranslate2 (built on OpenBLAS, without oneDNN) has no fast int8
# path: int8 decoded 4-5 times slower than float32 there. So on Haiku the
# int8 types, and "default" (which may pick one), run in float32.
HAIKU = sys.platform.startswith('haiku')


def compute_type_for(asked: str) -> str:
    if HAIKU and (asked == 'default' or asked.startswith('int8')):
        return 'float32'
    return asked


_lock = threading.Lock()          # one decode at a time: the model is shared
_loaded: tuple[Settings, WhisperModel] | None = None


def load(settings: Settings, path) -> WhisperModel:
    """The model, loaded once and kept while the settings stay the same."""
    global _loaded
    with _lock:
        if _loaded is not None and _loaded[0] == settings:
            return _loaded[1]
        _loaded = None
        model = WhisperModel(str(path), device=settings.device,
                             compute_type=compute_type_for(settings.compute_type))
        _loaded = (settings, model)
        return model


def loaded() -> WhisperModel | None:
    return _loaded[1] if _loaded is not None else None


def transcribe_phrase(model: WhisperModel, audio: np.ndarray, language: str | None,
                      quick: bool = False) -> tuple[str, str]:
    """(text, language) of one phrase. `quick` is for the interim text shown while
    the phrase is still being spoken: greedy, no temperature fallback."""
    options = dict(language=language, condition_on_previous_text=False, without_timestamps=True,
                   vad_filter=False)
    if quick:
        options.update(beam_size=1, best_of=1, temperature=0.0)
    with _lock:
        segments, info = model.transcribe(audio, **options)
        text = ' '.join(s.text.strip() for s in segments if s.text.strip())
    return text.strip(), info.language


def transcribe_file(model: WhisperModel, audio: np.ndarray, language: str | None, cancel):
    """Yield (start, end, text) of a whole recording, as faster-whisper finds
    them with its own VAD filter; stops between two when `cancel()` says so."""
    with _lock:
        segments, _info = model.transcribe(audio, language=language, vad_filter=True,
                                           vad_parameters={'min_silence_duration_ms': 500})
        for segment in segments:
            if cancel():
                return
            text = segment.text.strip()
            if text:
                yield round(segment.start, 3), round(segment.end, 3), text


def speech(audio: np.ndarray, min_silence_ms: int, pad_ms: int = 100) -> list[tuple[int, int]]:
    """Silero VAD's stretches of speech in `audio`, as (start, end) sample offsets."""
    if len(audio) < 512:
        return []
    found = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=min_silence_ms,
                                                    speech_pad_ms=pad_ms, min_speech_duration_ms=150))
    return [(int(s['start']), int(s['end'])) for s in found]


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
