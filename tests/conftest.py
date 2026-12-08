"""Shared helpers: the add-on as Subtitld runs it, and test audio.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
JFK = Path(__file__).resolve().parent / 'data' / 'jfk.wav'
RATE = 16000


def bursts(pattern) -> np.ndarray:
    """Tone for each (seconds, True) and silence for each (seconds, False), as float32."""
    out = []
    for seconds, loud in pattern:
        n = int(seconds * RATE)
        t = np.arange(n) / RATE
        out.append((0.3 * np.sin(2 * np.pi * 220 * t) if loud else np.zeros(n)).astype(np.float32))
    return np.concatenate(out)


def write_wav(path: Path, audio: np.ndarray, rate: int = RATE, channels: int = 1) -> Path:
    pcm = (np.clip(audio, -1, 1) * 32767).astype('<i2')
    if channels > 1:
        pcm = np.repeat(pcm, channels)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


class Addon:
    """The add-on on the protocol: `python -m realtimestt_addon`, or the binary
    $REALTIMESTT_TEST_BINARY names. A watchdog kills it if it hangs."""

    def __init__(self, tmp_path: Path, binary: str = '', timeout: float = 120, **env):
        environ = dict(os.environ, SUBTITLD_TEMP_DIR=str(tmp_path), **env)
        environ.setdefault('SUBTITLD_MODELS_DIR', str(tmp_path / 'models'))
        if binary:
            cmd = [binary]
        else:
            environ['PYTHONPATH'] = str(REPO) + os.pathsep + environ.get('PYTHONPATH', '')
            cmd = [sys.executable, '-m', 'realtimestt_addon']
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=open(tmp_path / 'addon.err', 'w'), env=environ, cwd=tmp_path)
        self.timer = threading.Timer(timeout, self.proc.kill)
        self.timer.start()

    def send(self, frame: dict) -> None:
        self.proc.stdin.write((json.dumps(frame) + '\n').encode())
        self.proc.stdin.flush()

    def read(self) -> dict:
        line = self.proc.stdout.readline()
        assert line, 'the add-on closed its output (crashed or timed out)'
        return json.loads(line)

    def until_terminal(self, req_id: str) -> list[dict]:
        """Every frame of `req_id` up to its result or error, in order."""
        frames = []
        while True:
            frame = self.read()
            if frame.get('id') != req_id:
                continue
            frames.append(frame)
            if frame['type'] in ('result', 'error'):
                return frames

    def close(self) -> int:
        try:
            self.send({'type': 'shutdown'})
        except (BrokenPipeError, OSError):
            pass
        try:
            return self.proc.wait(timeout=30)
        finally:
            self.timer.cancel()
            self.proc.kill()


def stream(addon: Addon, sid: str, audio: np.ndarray, options: dict | None = None,
           chunk_sec: float = 0.1, language: str = 'en') -> list[dict]:
    """Stream `audio` as the host does, stop, and return the session's frames."""
    import base64
    addon.send({'id': sid, 'type': 'asr.stream', 'params': {'language': language, 'options': options or {}}})
    pcm = (np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes()
    step = int(chunk_sec * RATE) * 2
    for offset in range(0, len(pcm), step):
        addon.send({'id': sid, 'type': 'asr.audio', 'data': {'pcm': base64.b64encode(pcm[offset:offset + step]).decode()}})
    addon.send({'id': sid, 'type': 'asr.stop'})
    return addon.until_terminal(sid)


def pytest_configure(config):
    config.addinivalue_line('markers', "weights: needs a faster-whisper model in the cache")
