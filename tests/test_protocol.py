"""The add-on as Subtitld runs it, in fake mode (no model): the frames the host parses.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import numpy as np
from conftest import JFK, RATE, Addon, bursts, stream, write_wav

from realtimestt_addon import ADDON_ID, __version__
from realtimestt_addon.__main__ import _read_wav

FAKE = {'SUBTITLD_REALTIMESTT_FAKE': '1'}


def test_hello_names_both_tasks(tmp_path):
    addon = Addon(tmp_path, **FAKE)
    try:
        hello = addon.read()
        assert hello['type'] == 'hello' and hello['addon'] == ADDON_ID and hello['version'] == __version__
        assert [c['task'] for c in hello['capabilities']] == ['asr.transcribe', 'asr.stream']
    finally:
        assert addon.close() == 0


def test_transcribe_answers_with_partials_and_a_result(tmp_path):
    addon = Addon(tmp_path, **FAKE)
    try:
        addon.read()
        addon.send({'type': 'ready', 'host': 'test'})
        addon.send({'id': 'a', 'type': 'asr.transcribe', 'params': {'audio_path': str(JFK), 'language': 'en'}})
        frames = addon.until_terminal('a')
        assert [f['type'] for f in frames] == ['partial', 'result']
        segment = frames[-1]['data']['segments'][0]
        assert segment['text'] == 'hello world' and abs(segment['end'] - 11.0) < 0.05
        addon.send({'id': 'b', 'type': 'asr.transcribe', 'params': {'audio_path': str(tmp_path / 'none.wav')}})
        assert addon.until_terminal('b')[-1]['code'] == 'bad_params'
        addon.send({'id': 'c', 'type': 'tts.synthesize', 'params': {}})
        assert addon.until_terminal('c')[-1]['code'] == 'bad_params'
    finally:
        assert addon.close() == 0


def test_a_stream_sends_interims_finals_and_a_result(tmp_path):
    addon = Addon(tmp_path, **FAKE)
    try:
        addon.read()
        audio = bursts([(0.5, False), (2.0, True), (1.0, False), (1.5, True), (1.0, False)])
        frames = stream(addon, 's1', audio)
        finals = [f['data'] for f in frames if f['type'] == 'partial' and f['data']['final']]
        assert [f['text'] for f in finals] == ['sentence 1', 'sentence 2']
        assert abs(finals[1]['start'] - 3.5) < 0.05
        result = frames[-1]
        assert result['type'] == 'result' and [s['text'] for s in result['data']['segments']] == ['sentence 1', 'sentence 2']
        # A second session on the same process.
        assert [s['text'] for s in stream(addon, 's2', bursts([(1.0, True)]))[-1]['data']['segments']] == ['sentence 1']
    finally:
        assert addon.close() == 0


def test_shutdown_finishes_a_live_stream(tmp_path):
    import base64
    addon = Addon(tmp_path, **FAKE)
    try:
        addon.read()
        addon.send({'id': 's', 'type': 'asr.stream', 'params': {'language': 'en'}})
        pcm = (bursts([(1.0, True)]) * 32767).astype('<i2').tobytes()
        addon.send({'id': 's', 'type': 'asr.audio', 'data': {'pcm': base64.b64encode(pcm).decode()}})
        addon.send({'type': 'shutdown'})
        assert addon.until_terminal('s')[-1]['type'] == 'result'
    finally:
        assert addon.proc.wait(timeout=30) == 0
        addon.timer.cancel()


def test_wavs_are_read_as_16k_mono(tmp_path):
    tone = bursts([(1.0, True)])
    assert np.allclose(_read_wav(str(write_wav(tmp_path / 'a.wav', tone))), tone, atol=1e-4)
    stereo_44k = _read_wav(str(write_wav(tmp_path / 'b.wav', tone, rate=44100, channels=2)))
    assert abs(len(stereo_44k) - round(RATE * RATE / 44100)) <= 1 and stereo_44k.dtype == np.float32


def test_tqdm_lock_starts_no_process():
    """faster-whisper's tqdm bars must not make a multiprocessing lock: on macOS
    that runs the frozen add-on again as a resource tracker (a hung session)."""
    import multiprocessing.synchronize

    import tqdm

    import realtimestt_addon.engine  # noqa: F401
    lock = tqdm.tqdm.get_lock()
    assert not any(isinstance(lk, multiprocessing.synchronize.SemLock) for lk in getattr(lock, 'locks', [lock]))
