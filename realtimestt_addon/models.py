"""The faster-whisper models: where they live, and fetching them.

Each model is the CTranslate2 conversion Systran publishes on Hugging Face,
pinned in models.json (tools/pin_models.py) to a revision, with each file's
size and sha256. It is downloaded the first time it is needed into the host's
model cache, $SUBTITLD_MODELS_DIR/realtimestt/faster-whisper-<size>/, and an
interrupted download resumes. $HF_ENDPOINT points it at a mirror.
"""

from __future__ import annotations

import hashlib
import json
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from realtimestt_addon import ADDON_ID, __version__

PINS = json.loads((Path(__file__).resolve().parent / 'models.json').read_text(encoding='utf-8'))
DEFAULT = 'small'
_CHUNK = 1 << 20
_VERIFIED = '.verified'


class Cancelled(Exception):
    """The request was cancelled."""


class DownloadError(Exception):
    """The model could not be fetched, or did not check out."""


def cache_root() -> Path:
    """$SUBTITLD_MODELS_DIR/<add-on id>, or the user's cache when the host sets none."""
    base = (os.environ.get('SUBTITLD_MODELS_DIR') or '').strip()
    root = Path(os.path.expanduser(base)) if base else Path.home() / '.cache' / 'subtitld' / 'models'
    return root / ADDON_ID


def folder(size: str) -> Path:
    return cache_root() / f'faster-whisper-{size}'


def present(size: str) -> bool:
    """Every file there at its pinned size, checked once by sha256 at this revision."""
    pin = PINS[size]
    where = folder(size)
    try:
        if (where / _VERIFIED).read_text(encoding='utf-8').strip() != pin['revision']:
            return False
    except OSError:
        return False
    return all((where / name).is_file() and (where / name).stat().st_size == length
               for name, length, _sha in pin['files'])


def missing_bytes(size: str) -> int:
    where = folder(size)
    total = 0
    for name, length, _sha in PINS[size]['files']:
        path = where / name
        if path.is_file() and path.stat().st_size == length:
            continue
        part = where / (name + '.part')
        total += max(0, length - (part.stat().st_size if part.is_file() else 0))
    return total


def _sha256(path: Path, cancel: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(_CHUNK * 8):
            if cancel():
                raise Cancelled()
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, dest: Path, length: int, sha256: str,
           on_bytes: Callable[[int], None], cancel: Callable[[], bool]) -> None:
    part = dest.with_name(dest.name + '.part')
    have = part.stat().st_size if part.is_file() else 0
    if have > length:
        part.unlink()
        have = 0
    if have < length:
        headers = {'User-Agent': f'subtitld-{ADDON_ID}-addon/{__version__}'}
        if have:
            headers['Range'] = f'bytes={have}-'
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60,
                                        context=ssl.create_default_context()) as response:
                if have and response.status != 206:
                    have = 0   # the server ignored the range: start over
                on_bytes(have)
                with part.open('ab' if have else 'wb') as out:
                    while chunk := response.read(_CHUNK):
                        if cancel():
                            raise Cancelled()
                        out.write(chunk)
                        on_bytes(len(chunk))
        except urllib.error.HTTPError as exc:
            raise DownloadError(f'{dest.name}: HTTP {exc.code} from {url}') from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise DownloadError(f'{dest.name}: {getattr(exc, "reason", exc)}') from exc
    got = part.stat().st_size
    if got != length:
        raise DownloadError(f'{dest.name}: got {got:,} bytes, expected {length:,}. Try again to resume.')
    if _sha256(part, cancel) != sha256:
        part.unlink()
        raise DownloadError(f'{dest.name} does not match its pinned sha256; the download was discarded.')
    os.replace(part, dest)


def ensure(size: str, progress: Callable[[int, int], None], cancel: Callable[[], bool]) -> Path:
    """The model's folder, downloading whatever is missing. `progress(done, total)` is in bytes."""
    where = folder(size)
    if present(size):
        return where
    pin = PINS[size]
    where.mkdir(parents=True, exist_ok=True)
    endpoint = (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co').rstrip('/')
    total = missing_bytes(size)
    done = 0

    def on_bytes(count: int) -> None:
        nonlocal done
        done += count
        progress(min(done, total), total)

    for name, length, sha256 in pin['files']:
        dest = where / name
        if dest.is_file() and dest.stat().st_size == length and _sha256(dest, cancel) == sha256:
            continue
        part = where / (name + '.part')
        done -= part.stat().st_size if part.is_file() else 0   # _fetch counts what is on disk again
        _fetch(f'{endpoint}/{pin["repo"]}/resolve/{pin["revision"]}/{name}', dest, length, sha256,
               on_bytes, cancel)
    (where / _VERIFIED).write_text(pin['revision'] + '\n', encoding='utf-8')
    return where
