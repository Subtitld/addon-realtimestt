"""The live session's decisions, with stand-in models: where phrases end, what
is sent while someone speaks, and what stopping finishes.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import threading

import numpy as np
from conftest import RATE, bursts

from realtimestt_addon import stream
from realtimestt_addon.__main__ import _fake_speech


class Recorder:
    def __init__(self):
        self.frames, self.decoded = [], []
        self.lock = threading.Lock()

    def send(self, frame):
        with self.lock:
            self.frames.append(frame)

    def transcribe(self, audio, quick):
        self.decoded.append((round(len(audio) / RATE, 2), quick))
        return f'{"interim" if quick else "phrase"} {len(audio) / RATE:.1f}s'

    def finals(self):
        return [f['data'] for f in self.frames if f['type'] == 'partial' and f['data']['final']]

    def interims(self):
        return [f['data'] for f in self.frames if f['type'] == 'partial' and not f['data']['final']]


def run(audio, chunk_sec=0.1, realtime=True, prepare=lambda: None, paced=False):
    rec = Recorder()
    session = stream.StreamSession('s', rec.send, prepare, rec.transcribe, _fake_speech, realtime=realtime,
                                   log=lambda m: None)
    session.start()
    step = int(chunk_sec * RATE)
    for offset in range(0, len(audio), step):
        session.feed(audio[offset:offset + step])
        if paced:
            session.thread.join(0.002)
    session.stop()
    session.thread.join(30)
    assert not session.thread.is_alive()
    return rec, session


def test_each_pause_ends_a_phrase_with_its_times():
    audio = bursts([(0.5, False), (2.0, True), (1.0, False), (1.5, True), (1.0, False), (1.0, True), (0.5, False)])
    rec, session = run(audio, paced=True)
    finals = rec.finals()
    assert [round(f['end'] - f['start'], 1) for f in finals] == [2.0, 1.5, 1.0]
    assert abs(finals[0]['start'] - 0.5) < 0.05 and abs(finals[1]['start'] - 3.5) < 0.05
    assert rec.frames[-1] == {'id': 's', 'type': 'result', 'data': {'segments': session.segments}}
    assert [f['text'] for f in finals] == [s['text'] for s in session.segments]


def test_audio_that_piled_up_is_still_split_at_its_pauses():
    audio = bursts([(1.0, True), (1.0, False), (1.0, True), (1.0, False), (1.0, True)])
    rec, _session = run(audio, chunk_sec=5.0)   # one chunk: everything arrives at once
    assert [round(f['end'] - f['start'], 1) for f in rec.finals()] == [1.0, 1.0, 1.0]


def test_a_lone_word_joins_the_next_phrase():
    audio = bursts([(0.3, True), (0.8, False), (1.0, True), (1.0, False)])
    rec, _session = run(audio, chunk_sec=5.0)   # both already there when the worker looks
    assert [round(f['end'] - f['start'], 1) for f in rec.finals()] == [2.1]


def test_a_short_pause_does_not_end_a_phrase():
    audio = bursts([(1.0, True), (0.4, False), (1.0, True), (1.0, False)])
    rec, _session = run(audio, paced=True)
    assert [round(f['end'] - f['start'], 1) for f in rec.finals()] == [2.4]


def test_interim_text_while_speaking_only_when_asked():
    audio = bursts([(4.0, True), (1.0, False)])
    rec, _session = run(audio, paced=True)
    assert rec.interims() and all(i['start'] == i['end'] == 0.0 for i in rec.interims())
    quiet, _session = run(audio, paced=True, realtime=False)
    assert quiet.interims() == [] and [q for _len, q in quiet.decoded] == [False]


def test_stopping_mid_phrase_finishes_it():
    audio = bursts([(0.2, False), (2.0, True)])
    rec, _session = run(audio, paced=True)
    finals = rec.finals()
    assert len(finals) == 1 and abs(finals[0]['end'] - 2.2) < 0.05
    assert rec.frames[-1]['type'] == 'result'


def test_a_long_monologue_is_cut_for_whisper():
    pattern = []
    for _ in range(8):
        pattern += [(4.0, True), (0.35, False)]    # pauses too short to end a phrase
    rec, _session = run(bursts(pattern), paced=True)
    lengths = [f['end'] - f['start'] for f in rec.finals()]
    assert len(lengths) >= 2 and max(lengths) <= stream.MAX_PHRASE_SEC + 0.01
    assert abs(sum(lengths) - (8 * 4.35 - 0.35)) < 0.5


def test_silence_alone_sends_nothing_and_keeps_little():
    rec, session = run(np.zeros(10 * RATE, dtype=np.float32), paced=True)
    assert rec.finals() == [] and rec.interims() == []
    assert session._received - session._base <= (stream.KEEP_IDLE_SEC + stream.STEP_SEC + 0.2) * RATE
    assert rec.frames == [{'id': 's', 'type': 'result', 'data': {'segments': []}}]


def test_a_model_that_cannot_load_is_one_error():
    class Gone(Exception):
        code = 'network_unavailable'

    def prepare():
        raise Gone('no network')
    rec, _session = run(bursts([(1.0, True)]), prepare=prepare)
    assert rec.frames == [{'id': 's', 'type': 'error', 'code': 'network_unavailable', 'message': 'no network'}]


def test_pieces_cut_long_phrases_at_pauses():
    limit = int(stream.MAX_PHRASE_SEC * RATE)
    spans = [(0, 10 * RATE), (11 * RATE, 20 * RATE), (21 * RATE, 30 * RATE)]
    assert stream._pieces(spans) == [(0, 20 * RATE), (21 * RATE, 30 * RATE)]
    assert stream._pieces([(0, limit * 2 + 5)]) == [(0, limit), (limit, 2 * limit), (2 * limit, 2 * limit + 5)]
