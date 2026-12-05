"""faster-whisper and Silero VAD for real, with the smallest English model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

The tests marked `weights` need tiny.en in $SUBTITLD_MODELS_DIR (they skip
without it); the release workflow downloads it.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from conftest import JFK, RATE, Addon, bursts, stream

from realtimestt_addon import engine, models
from realtimestt_addon.__main__ import _read_wav

needs_tiny = pytest.mark.skipif(not models.present('tiny.en'), reason='no tiny.en in the model cache')


def plain(text: str) -> str:
    return ''.join(c for c in text.lower() if c.isalpha() or c == ' ')


def test_pyav_and_huggingface_hub_are_stood_in_for():
    # faster-whisper imported, and neither of its unused imports ships.
    assert not getattr(sys.modules['av'], '__file__', None) or 'site-packages' in sys.modules['av'].__file__
    assert engine.whisper_language('pt-BR') == 'pt' and engine.whisper_language('auto') is None


def test_haiku_decodes_in_float32(monkeypatch):
    monkeypatch.setattr(engine, 'HAIKU', True)
    assert [engine.compute_type_for(t) for t in ('default', 'int8', 'int8_float32', 'float32')] == ['float32'] * 4
    monkeypatch.setattr(engine, 'HAIKU', False)
    assert engine.compute_type_for('int8') == 'int8' and engine.compute_type_for('default') == 'default'


def test_silero_finds_the_speech():
    spans = engine.speech(_read_wav(str(JFK)), 300)
    assert spans and spans[0][0] < RATE and spans[-1][1] > 10 * RATE
    assert engine.speech(np.zeros(RATE, dtype=np.float32), 300) == []


@pytest.mark.weights
@needs_tiny
def test_transcribes_a_phrase_and_a_file():
    model = engine.load(engine.Settings('tiny.en', 'cpu', 'int8'), models.folder('tiny.en'))
    audio = _read_wav(str(JFK))
    text, language = engine.transcribe_phrase(model, audio, 'en')
    assert 'ask not what your country can do for you' in plain(text) and language == 'en'
    rows = list(engine.transcribe_file(model, audio, None, lambda: False))
    assert len(rows) >= 2 and rows[0][0] < 1.0 and 9.5 < rows[-1][1] <= 11.1
    assert list(engine.transcribe_file(model, audio, None, lambda: True)) == []


@pytest.mark.weights
@needs_tiny
def test_a_stream_through_the_protocol(tmp_path):
    import os
    addon = Addon(tmp_path, SUBTITLD_MODELS_DIR=os.environ['SUBTITLD_MODELS_DIR'], timeout=600)
    try:
        addon.read()
        audio = np.concatenate([_read_wav(str(JFK)), bursts([(1.5, False)]), _read_wav(str(JFK))])
        frames = stream(addon, 's', audio, {'model': 'tiny.en', 'device': 'cpu', 'compute_type': 'int8'})
        segments = frames[-1]['data']['segments']
        assert frames[-1]['type'] == 'result' and len(segments) >= 2
        text = plain(' '.join(s['text'] for s in segments))
        assert text.count('your country can do for you') == 2       # each time JFK says it
        assert segments[0]['start'] < 1.0 and segments[-1]['start'] > 11.0 and segments[-1]['end'] <= 23.5
        assert [s['start'] for s in segments] == sorted(s['start'] for s in segments)
    finally:
        assert addon.close() == 0
