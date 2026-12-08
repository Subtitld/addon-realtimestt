# Live Whisper add-on for Subtitld (id `realtimestt`)

Offline speech-to-text for [Subtitld](https://subtitld.org) with
[Whisper](https://github.com/openai/whisper) on
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2), and
[Silero VAD](https://github.com/snakers4/silero-vad) to hear the pauses.
Linux, macOS (Apple Silicon), Windows and Haiku.

It serves two tasks:

- `asr.stream`, for Subtitld's **Record mode**: the host streams the
  microphone, text appears while someone speaks, and each phrase is written,
  timed, once they pause;
- `asr.transcribe`, for the **Import** panel (a whole recording) or a phrase
  the host cut.

Until 0.1.2 this add-on wrapped the RealtimeSTT library, which brought
PyTorch, PyAudio and SciPy along. 26.12.1 does the streaming itself on
faster-whisper alone: the archive is about 130 MB instead of gigabytes, and
it runs on Haiku too. The id stays `realtimestt`, so an installed copy
updates in place and keeps its settings.

## Settings

| Setting | Default | |
|---|---|---|
| Model | `small` | `tiny` 78 MB, `base` 148 MB, `small` 486 MB, `medium` 1.5 GB, `large-v3` 3.1 GB; `.en` ones are English only |
| Device | `auto` | `auto` uses an NVIDIA GPU when CTranslate2 finds CUDA, else the CPU |
| Compute type | `default` | `int8` is fastest on a CPU, `float16` on a GPU |
| Stream interim results | on | text while a phrase is still spoken; off: only each phrase's final text |

Each comes from the request's `options`, else from `REALTIMESTT_<KEY>` as
Subtitld sets it from Configure.

The model downloads the first time it is needed, from Systran's CTranslate2
conversions on Hugging Face, pinned to a revision with every file's sha256
(`realtimestt_addon/models.json`, made by `tools/pin_models.py`), into
Subtitld's model cache (`$SUBTITLD_MODELS_DIR/realtimestt/`). An interrupted
download resumes; `HF_ENDPOINT` points it at a mirror.

## How it works

**Live (`asr.stream`).** The audio is kept from the end of the last phrase
on, and a worker looks at it four times a second. Silero VAD finds the
speech; a pause of 0.6 seconds ends a phrase (a stretch under 0.6 s stays
with the next one: Whisper mishears a word alone), and a phrase is cut at
its latest pause once it passes 25 seconds. Each phrase's text, from a full
decode, goes to the host timed in seconds from the start of the stream.
While a phrase is still being spoken, a quick greedy decode of it goes out
about once a second. Stopping finishes the phrase in progress and answers
with every phrase. A slow machine falls behind rather than dropping audio:
it sends fewer interims, and the phrases still come out whole.

**A recording (`asr.transcribe`).** faster-whisper's own transcription,
with its VAD filter, one cue per segment, sent as it is found; a cancel
stops between two.

faster-whisper imports PyAV and huggingface_hub when it loads, and uses them
only to decode files and download models, which the add-on does itself:
empty stand-ins take their place (`engine.py`), so neither ships.

On Haiku the add-on runs on HaikuPorts' Python 3.14, with numpy and
CTranslate2, tokenizers and onnxruntime from hpkg.subtitld.org. CTranslate2
there has no fast int8 path (int8 decoded 4–5 times slower than float32), so
on Haiku the int8 types and `default` run in float32. Live text is only
practical there with `tiny` or `base`.

## Building

```bash
pip install -e '.[build,dev]'
pytest                                    # tests needing a model skip without tiny.en in the cache
pyinstaller pyinstaller.spec --noconfirm
dist/realtimestt-addon/realtimestt-addon --self-test
REALTIMESTT_TEST_BINARY=$PWD/dist/realtimestt-addon/realtimestt-addon \
REALTIMESTT_TEST_MODELS_DIR=~/.cache/subtitld/models pytest tests/test_installed.py
python tools/build_haiku.py               # the Haiku zip (pure Python, builds anywhere)
```

The release workflow builds Linux, macOS and Windows, proves each frozen
archive transcribes and streams with tiny.en, builds the Haiku zip, and
publishes them on a tag `v<version>` matching `manifest.json`.

## Licence

MIT. faster-whisper is MIT, CTranslate2 MIT, tokenizers Apache-2.0,
onnxruntime MIT, Silero VAD MIT; the Whisper models are MIT (OpenAI),
converted by Systran.
