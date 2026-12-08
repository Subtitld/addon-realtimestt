#!/usr/bin/env python3
"""Subtitld speech-to-text add-on: live and file transcription with faster-whisper.

Serves ``asr.stream`` for Subtitld's Record mode (the host streams the
microphone; text comes back while someone speaks, and each phrase once they
pause, see stream.py) and ``asr.transcribe`` for a recording (the Import
panel, or one phrase the host cut). faster-whisper runs Whisper on
CTranslate2; Silero VAD finds the pauses (engine.py).

Protocol (JSON, one object per line, over stdio):

  us -> host   {"type":"hello","protocol":1,"addon":"realtimestt",...}
  host -> us   {"type":"ready","host":"<ver>"}
  host -> us   {"id","type":"asr.transcribe","params":{audio_path,language,options}}
  us -> host   {"id","type":"progress","value":0..1,"message":str}
  us -> host   {"id","type":"partial","data":{start,end,text,speaker}}   (repeatable)
  us -> host   {"id","type":"result","data":{"segments":[{start,end,text,speaker},...]}}
  us -> host   {"id","type":"error","code":str,"message":str}
  host -> us   {"id","type":"asr.stream","params":{language,options}}
  host -> us   {"id","type":"asr.audio","data":{"pcm":<base64 16 kHz mono int16>}}
  host -> us   {"id","type":"asr.stop"}
  us -> host   partial {..., "final": false} while speaking, {..., "final": true} per phrase;
               result {"segments": [...]} once stopped
  host -> us   {"type":"cancel","target":<id>} | {"type":"shutdown"}

Options come from the request's ``options``, else from ``REALTIMESTT_<KEY>``
as Subtitld sets them from Configure:

  MODEL         tiny | base | small | medium | large-v3 | <size>.en   default: small
  DEVICE        auto | cpu | cuda                                     default: auto
  COMPUTE_TYPE  default | int8 | float16 | ...                        default: default
  REALTIME      0 to send no interim text while someone speaks        default: 1

Set ``SUBTITLD_REALTIMESTT_FAKE=1`` to answer without a model (a fixed text,
and pauses found by loudness): the protocol tests use it.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import wave

import numpy as np

from realtimestt_addon import ADDON_ID, PROTOCOL_VERSION, __version__, models

# Host env-var convention: `addon_id.replace('-', '_').upper() + '_'`.
_ENV_PREFIX = ADDON_ID.replace('-', '_').upper() + '_'
RATE = 16000

_SEND_LOCK = threading.Lock()   # workers send frames too

# The JSON protocol owns the process's real stdin/stdout. main() hands library
# code harmless stand-ins, so nothing else can read a host frame or write into
# the frame stream.
_PROTO_IN = sys.stdin
_PROTO_OUT = sys.stdout


def _claim_protocol_stdio() -> None:
    global _PROTO_IN, _PROTO_OUT
    _PROTO_IN, _PROTO_OUT = sys.stdin, sys.stdout
    sys.stdin = open(os.devnull, encoding='utf-8')   # stray input() -> EOFError
    sys.stdout = sys.stderr                          # stray print() -> the log


def _send(frame: dict) -> None:
    line = json.dumps(frame, separators=(',', ':')) + '\n'
    with _SEND_LOCK:
        _PROTO_OUT.write(line)
        _PROTO_OUT.flush()


def _log(msg: str) -> None:
    sys.stderr.write(f'[realtimestt] {msg}\n')
    sys.stderr.flush()


def _fake() -> bool:
    return os.environ.get('SUBTITLD_REALTIMESTT_FAKE') == '1'


class _Failure(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------- #
# Options                                                                      #
# --------------------------------------------------------------------------- #
def _option(options: dict, key: str, default: str) -> str:
    value = options.get(key) if isinstance(options, dict) else None
    if value is None or str(value).strip() == '':
        value = os.environ.get(_ENV_PREFIX + key.upper(), '')
    value = str(value).strip()
    return value or default


def _settings(options: dict):
    from realtimestt_addon import engine
    size = _option(options, 'model', models.DEFAULT)
    if size not in models.PINS:
        _log(f'unknown model {size!r}; using {models.DEFAULT}')
        size = models.DEFAULT
    return engine.Settings(model=size, device=_option(options, 'device', 'auto'),
                           compute_type=_option(options, 'compute_type', 'default'))


def _realtime(options: dict) -> bool:
    return _option(options, 'realtime', '1').lower() not in ('0', 'false', 'no', 'off')


# --------------------------------------------------------------------------- #
# Audio                                                                        #
# --------------------------------------------------------------------------- #
def _read_wav(path: str) -> np.ndarray:
    """A WAV as 16 kHz mono float32. Subtitld sends 16 kHz mono int16; others
    are mixed down and resampled (linearly: good enough for speech)."""
    with wave.open(path, 'rb') as w:
        channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        frames = w.readframes(w.getnframes())
    if width == 2:
        audio = np.frombuffer(frames, dtype='<i2').astype(np.float32) / 32768.0
    elif width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        audio = np.frombuffer(frames, dtype='<i4').astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f'{width * 8}-bit WAV is not supported')
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != RATE and len(audio):
        length = int(round(len(audio) * RATE / rate))
        audio = np.interp(np.linspace(0, len(audio) - 1, length), np.arange(len(audio)), audio).astype(np.float32)
    return audio


# --------------------------------------------------------------------------- #
# The model                                                                    #
# --------------------------------------------------------------------------- #
def _model(settings, req_id, cancel=lambda: False):
    """The loaded model, downloading it first if need be (with progress frames)."""
    from realtimestt_addon import engine
    last = [0.0]

    def progress(done: int, total: int) -> None:
        now = time.monotonic()
        if now - last[0] >= 1.0 or done >= total:
            last[0] = now
            _send({'id': req_id, 'type': 'progress', 'value': 0.3 * done / max(total, 1),
                   'message': f'Downloading Whisper {settings.model}, once: '
                              f'{done / 1e6:.0f} of {total / 1e6:.0f} MB'})

    try:
        path = models.ensure(settings.model, progress, cancel)
    except models.Cancelled:
        raise
    except models.DownloadError as exc:
        raise _Failure('network_unavailable', f'Could not download Whisper {settings.model}: {exc}') from exc
    except OSError as exc:
        raise _Failure('disk_full' if exc.errno == 28 else 'internal', f'Whisper {settings.model}: {exc}') from exc
    try:
        return engine.load(settings, path)
    except Exception as exc:
        raise _Failure('model_missing', f'Whisper {settings.model} could not be loaded: {exc}') from exc


def _fake_speech(audio: np.ndarray) -> list:
    """Stretches louder than -40 dBFS, in 10 ms blocks, joined across gaps under 0.3 s."""
    block = RATE // 100
    loud = [i for i in range(len(audio) // block) if np.abs(audio[i * block:(i + 1) * block]).max() > 0.01]
    spans = []
    for i in loud:
        if spans and i * block - spans[-1][1] < 0.3 * RATE:
            spans[-1][1] = (i + 1) * block
        else:
            spans.append([i * block, (i + 1) * block])
    return [tuple(s) for s in spans]


# --------------------------------------------------------------------------- #
# Live streaming (asr.stream / asr.audio / asr.stop)                           #
# --------------------------------------------------------------------------- #
_STREAMS: dict = {}       # live sessions by request id
_FINISHING: list = []     # stopped sessions still sending their last phrase


def _handle_stream_start(frame: dict) -> None:
    from realtimestt_addon.stream import StreamSession
    sid = frame.get('id')
    params = frame.get('params', {}) or {}
    options = params.get('options') if isinstance(params.get('options'), dict) else {}
    asked = params.get('language', '')
    holder = {'model': None, 'settings': None, 'language': None}

    if _fake():
        counter = [0]

        def prepare():
            pass

        def transcribe(audio, quick):
            if quick:
                return f'interim {len(audio) / RATE:.1f}s'
            counter[0] += 1
            return os.environ.get('SUBTITLD_REALTIMESTT_FAKE_TEXT', 'sentence') + f' {counter[0]}'
        speech = _fake_speech
    else:
        from realtimestt_addon import engine

        def prepare():
            holder['settings'] = _settings(options)
            holder['language'] = engine.whisper_language(_option(options, 'language', asked))
            holder['model'] = _model(holder['settings'], sid)

        def transcribe(audio, quick):
            text, heard = engine.transcribe_phrase(holder['model'], audio, holder['language'], quick)
            if not quick and holder['language'] is None and text:
                holder['language'] = heard   # keep to what the first phrase was in
            return text

        def speech(audio):
            return engine.speech(audio, min_silence_ms=300)

    session = StreamSession(sid, _send, prepare, transcribe, speech, realtime=_realtime(options), log=_log)
    _STREAMS[sid] = session
    session.start()


def _handle_stream_audio(frame: dict) -> None:
    session = _STREAMS.get(frame.get('id'))
    data = frame.get('data', {}) or {}
    if session is not None and data.get('pcm'):
        session.feed(np.frombuffer(base64.b64decode(data['pcm']), dtype='<i2').astype(np.float32) / 32768.0)


def _handle_stream_stop(frame: dict) -> None:
    session = _STREAMS.pop(frame.get('id'), None)
    if session is not None:
        session.stop()
        _FINISHING[:] = [s for s in _FINISHING if s.thread.is_alive()]
        _FINISHING.append(session)


# --------------------------------------------------------------------------- #
# A recording (asr.transcribe)                                                 #
# --------------------------------------------------------------------------- #
_CANCELS: dict = {}


def _handle_transcribe(frame: dict) -> None:
    req_id = frame.get('id')
    params = frame.get('params', {}) or {}
    audio_path = params.get('audio_path')
    if not audio_path or not os.path.isfile(audio_path):
        _send({'id': req_id, 'type': 'error', 'code': 'bad_params',
               'message': f'audio_path missing or not found: {audio_path!r}'})
        return
    cancel = threading.Event()
    _CANCELS[req_id] = cancel
    threading.Thread(target=_transcribe, args=(req_id, params, cancel), daemon=True).start()


def _transcribe(req_id, params: dict, cancel: threading.Event) -> None:
    try:
        try:
            audio = _read_wav(params['audio_path'])
        except Exception as exc:  # noqa: BLE001
            _send({'id': req_id, 'type': 'error', 'code': 'bad_audio', 'message': f'could not read audio: {exc}'})
            return
        duration = len(audio) / RATE
        options = params.get('options') if isinstance(params.get('options'), dict) else {}
        segments = []
        if _fake():
            text = os.environ.get('SUBTITLD_REALTIMESTT_FAKE_TEXT', 'hello world')
            segments.append({'start': 0.0, 'end': round(duration, 3), 'text': text, 'speaker': 'A'})
            _send({'id': req_id, 'type': 'partial', 'data': segments[0]})
        else:
            from realtimestt_addon import engine
            model = _model(_settings(options), req_id, cancel.is_set)
            language = engine.whisper_language(_option(options, 'language', params.get('language', '')))
            _send({'id': req_id, 'type': 'progress', 'value': 0.3, 'message': 'Transcribing...'})
            for start, end, text in engine.transcribe_file(model, audio, language, cancel.is_set):
                segment = {'start': start, 'end': end, 'text': text, 'speaker': 'A'}
                segments.append(segment)
                _send({'id': req_id, 'type': 'partial', 'data': segment})
                _send({'id': req_id, 'type': 'progress', 'value': 0.3 + 0.7 * min(1.0, end / max(duration, 0.01)),
                       'message': 'Transcribing...'})
        if cancel.is_set():
            raise models.Cancelled()
        _send({'id': req_id, 'type': 'result', 'data': {'segments': segments}})
    except models.Cancelled:
        _send({'id': req_id, 'type': 'error', 'code': 'cancelled', 'message': 'cancelled'})
    except _Failure as exc:
        _send({'id': req_id, 'type': 'error', 'code': exc.code, 'message': str(exc)})
    except Exception as exc:  # noqa: BLE001 — every request ends in one terminal frame
        _send({'id': req_id, 'type': 'error', 'code': 'internal', 'message': f'transcription failed: {exc}'})
    finally:
        _CANCELS.pop(req_id, None)


# --------------------------------------------------------------------------- #
# Self-test, and the frame loop                                                #
# --------------------------------------------------------------------------- #
def _self_test() -> int:
    """`realtimestt-addon --self-test`: check a (frozen) build offline, with no model.

    faster-whisper and CTranslate2 import, and Silero VAD runs from the ONNX
    model faster-whisper ships, on a second of silence and a second of tone.
    """
    failures = []
    try:
        import ctranslate2
        from realtimestt_addon import engine
        _log(f'self-test: CTranslate2 {ctranslate2.__version__}, CUDA devices {ctranslate2.get_cuda_device_count()}')
        tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(RATE) / RATE)).astype(np.float32)
        silent = engine.speech(np.zeros(RATE, dtype=np.float32), 300)
        _log(f'self-test: Silero VAD on silence {silent}, on a tone {engine.speech(tone, 300)}')
        if silent:
            failures.append(f'Silero VAD heard speech in silence: {silent}')
    except Exception as exc:  # noqa: BLE001
        failures.append(f'engine failed: {exc!r}')
    for failure in failures:
        _log(f'self-test FAILED: {failure}')
    if not failures:
        _log('self-test OK')
    return 1 if failures else 0


def _shutdown() -> None:
    for sid in list(_STREAMS):
        _handle_stream_stop({'id': sid})
    for cancel in list(_CANCELS.values()):
        cancel.set()
    deadline = time.monotonic() + 5.0
    for session in list(_FINISHING):
        session.thread.join(timeout=max(0.0, deadline - time.monotonic()))


def main() -> int:
    _claim_protocol_stdio()
    if '--version' in sys.argv[1:]:
        _PROTO_OUT.write(f'{ADDON_ID}-addon {__version__}\n')
        return 0
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    from realtimestt_addon.engine import LANGUAGES
    _send({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': __version__,
        'capabilities': [
            {'task': 'asr.transcribe', 'languages': LANGUAGES},
            {'task': 'asr.stream', 'languages': LANGUAGES},
        ],
    })

    for raw in _PROTO_IN:
        line = raw.strip()
        if not line:
            continue
        try:
            frame = json.loads(line)
        except json.JSONDecodeError as exc:
            _log(f'bad frame: {exc}')
            continue
        ftype = frame.get('type')
        if ftype == 'asr.transcribe':
            _handle_transcribe(frame)
        elif ftype == 'asr.stream':
            _handle_stream_start(frame)
        elif ftype == 'asr.audio':
            _handle_stream_audio(frame)
        elif ftype == 'asr.stop':
            _handle_stream_stop(frame)
        elif ftype == 'ready':
            continue
        elif ftype == 'cancel':
            target = _CANCELS.get(frame.get('target'))
            if target is not None:
                target.set()
        elif ftype == 'shutdown':
            _log('shutdown received')
            _shutdown()
            return 0
        else:
            _log(f'unknown frame type: {ftype!r}')
            if frame.get('id'):
                _send({'id': frame['id'], 'type': 'error', 'code': 'bad_params',
                       'message': f'unsupported frame type {ftype!r}'})
    _shutdown()
    return 0


if __name__ == '__main__':
    # A frozen add-on re-run as a multiprocessing helper runs that helper and exits.
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
