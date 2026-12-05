"""A live session (asr.stream): text while someone speaks, and each phrase once they pause.

The host streams 16 kHz mono int16 audio. It is kept from the end of the last
phrase on, and a worker thread looks at it a few times a second:

* Silero VAD finds the speech in it. A phrase ends where the speaker paused
  for END_SILENCE_SEC, or is cut at its latest pause once it runs past
  MAX_PHRASE_SEC (or at the end of the audio if it has none). Its text, from
  the full decode, goes to the host as a final partial, timed in seconds from
  the first sample of the stream.
* While a phrase is still being spoken, a quick greedy decode of it goes out
  every INTERIM_SEC as an interim partial (start and end 0), which the host
  shows and replaces.

Stopping finishes the phrase in progress, sends the result with every final
segment, and ends the worker. It runs on the worker, so the frame loop stays
free and the next session can start at once; the shared model decodes one at
a time.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

RATE = 16000
STEP_SEC = 0.25           # how much new audio before the worker looks again
END_SILENCE_SEC = 0.6     # a pause this long ends a phrase (RealtimeSTT's default)
MAX_PHRASE_SEC = 25.0     # Whisper hears 30 s at most; cut before
INTERIM_SEC = 1.0
MIN_INTERIM_SEC = 0.5     # no interim for less speech than this
MIN_PHRASE_SEC = 0.6      # shorter speech joins the next phrase, when there is one
KEEP_IDLE_SEC = 0.5       # with no speech, only this much is kept (pre-roll)


class StreamSession:
    """One asr.stream request.

    `prepare()` makes the model ready (it may download it); `transcribe(audio,
    quick)` returns the text of a phrase; `speech(audio)` returns Silero's
    (start, end) sample offsets in it. `send(frame)` writes a protocol frame.
    """

    def __init__(self, sid, send: Callable[[dict], None], prepare: Callable[[], None],
                 transcribe: Callable[[np.ndarray, bool], str],
                 speech: Callable[[np.ndarray], list], realtime: bool = True, log=print):
        self.sid = sid
        self._send = send
        self._prepare = prepare
        self._transcribe = transcribe
        self._speech = speech
        self._realtime = realtime
        self._log = log
        self.segments: list[dict] = []
        self._chunks: list[np.ndarray] = []
        self._base = 0            # stream position of the first kept sample
        self._received = 0        # samples received so far
        self._looked_at = 0       # _received when the worker last looked
        self._last_interim = 0.0
        self._interim_upto = 0
        self._stopping = False
        self._failed = False
        self._wake = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True, name=f'stream-{sid}')

    def start(self) -> None:
        self.thread.start()

    def feed(self, samples: np.ndarray) -> None:
        if not len(samples):
            return
        with self._wake:
            self._chunks.append(samples)
            self._received += len(samples)
            if self._received - self._looked_at >= STEP_SEC * RATE:
                self._wake.notify()

    def stop(self) -> None:
        with self._wake:
            self._stopping = True
            self._wake.notify()

    # ---- the worker -------------------------------------------------------
    def _run(self) -> None:
        try:
            self._prepare()
        except Exception as exc:  # noqa: BLE001 — one error frame, whatever went wrong
            self._failed = True
            self._send({'id': self.sid, 'type': 'error', 'code': getattr(exc, 'code', 'internal'),
                        'message': str(exc)})
            return
        while True:
            with self._wake:
                while not self._stopping and self._received - self._looked_at < STEP_SEC * RATE:
                    self._wake.wait(0.5)
                stopping = self._stopping
                self._looked_at = self._received
                audio = self._audio()
            try:
                self._look(audio, stopping)
            except Exception as exc:  # noqa: BLE001 — a bad decode must not end the session
                self._log(f'stream {self.sid}: {exc!r}')
            if stopping:
                break
        self._send({'id': self.sid, 'type': 'result', 'data': {'segments': list(self.segments)}})

    def _audio(self) -> np.ndarray:
        """Everything kept, as one array (the caller holds the lock)."""
        if len(self._chunks) > 1:
            self._chunks = [np.concatenate(self._chunks)]
        return self._chunks[0] if self._chunks else np.zeros(0, dtype=np.float32)

    def _drop(self, upto: int) -> None:
        """Forget the audio before `upto` samples into what is kept."""
        with self._wake:
            audio = self._audio()
            self._chunks = [audio[upto:]] if upto < len(audio) else []
            self._base += min(upto, len(audio))

    def _look(self, audio: np.ndarray, stopping: bool) -> None:
        end = len(audio)
        spans = self._speech(audio)
        if not spans:
            if end > (KEEP_IDLE_SEC + STEP_SEC) * RATE:
                self._drop(end - int(KEEP_IDLE_SEC * RATE))
            return
        # Phrases: speech between pauses of END_SILENCE_SEC. Audio that piled up
        # (a slow machine, a model still loading) can hold several.
        phrases, current = [], [spans[0]]
        for span in spans[1:]:
            # A word alone is too little for Whisper (it hears something else
            # in it): a stretch shorter than MIN_PHRASE_SEC stays with the next.
            if (span[0] - current[-1][1] >= END_SILENCE_SEC * RATE
                    and current[-1][1] - current[0][0] >= MIN_PHRASE_SEC * RATE):
                phrases.append(current)
                current = [span]
            else:
                current.append(span)
        if stopping or end - current[-1][1] >= END_SILENCE_SEC * RATE:
            phrases.append(current)
            current = []
        elif current[-1][1] - current[0][0] >= MAX_PHRASE_SEC * RATE:
            # Still talking, and too long for Whisper: what is before its
            # latest pause is a phrase now (or all of it, without one).
            inner = [k for k in range(1, len(current)) if current[k - 1][1] - current[0][0] >= 2 * RATE]
            cut = inner[-1] if inner else len(current)
            phrases.append(current[:cut])
            current = current[cut:]
        done = 0
        for phrase in phrases:
            for first, last in _pieces(phrase):
                self._final(audio[first:last], self._base + first, self._base + last)
            done = phrase[-1][1]
        if done:
            self._drop(done)
            self._interim_upto = 0
            audio, end = audio[done:], end - done
            current = [(s - done, e - done) for s, e in current]
        if not current:
            return
        first = current[0][0]
        now = time.monotonic()
        if (self._realtime and not stopping and now - self._last_interim >= INTERIM_SEC
                and end - first >= MIN_INTERIM_SEC * RATE and self._base + end > self._interim_upto):
            self._last_interim = now
            self._interim_upto = self._base + end
            text = self._transcribe(audio[first:end], True)
            if text and not self._stopping:
                self._send({'id': self.sid, 'type': 'partial',
                            'data': {'start': 0.0, 'end': 0.0, 'text': text, 'speaker': 'A', 'final': False}})

    def _final(self, phrase: np.ndarray, start: int, end: int) -> None:
        text = self._transcribe(phrase, False)
        if not text:
            return
        segment = {'start': round(start / RATE, 3), 'end': round(end / RATE, 3), 'text': text, 'speaker': 'A'}
        self.segments.append(segment)
        self._send({'id': self.sid, 'type': 'partial', 'data': {**segment, 'final': True}})


def _pieces(spans: list) -> list[tuple[int, int]]:
    """A phrase's spans as stretches of at most MAX_PHRASE_SEC, cut at its
    pauses (or, inside one long span, every MAX_PHRASE_SEC)."""
    limit = int(MAX_PHRASE_SEC * RATE)
    pieces = []
    first, last = spans[0]
    for start, end in spans[1:]:
        if end - first > limit:
            pieces.append((first, last))
            first = start
        last = end
    pieces.append((first, last))
    out = []
    for first, last in pieces:
        while last - first > limit:
            out.append((first, first + limit))
            first += limit
        out.append((first, last))
    return out
