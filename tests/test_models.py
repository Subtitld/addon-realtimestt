"""The model pins, and downloading against a stand-in Hugging Face.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from realtimestt_addon import ADDON_ID, __version__, models

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / 'manifest.json').read_text(encoding='utf-8'))


def test_every_offered_model_is_pinned():
    field = next(f for f in MANIFEST['config_schema']['fields'] if f['key'] == 'model')
    assert field['options'] == list(models.PINS) and field['default'] == models.DEFAULT
    for size, pin in models.PINS.items():
        assert pin['repo'] == f'Systran/faster-whisper-{size}' and re.fullmatch(r'[0-9a-f]{40}', pin['revision'])
        names = [name for name, _size, _sha in pin['files']]
        assert 'model.bin' in names and 'config.json' in names and 'tokenizer.json' in names
        assert all(length > 0 and re.fullmatch(r'[0-9a-f]{64}', sha) for _n, length, sha in pin['files'])


def test_versions_and_platforms_agree():
    pyproject = (REPO / 'pyproject.toml').read_text(encoding='utf-8')
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == __version__ == MANIFEST['version']
    assert MANIFEST['id'] == ADDON_ID and MANIFEST['platforms'] == ['linux', 'macos', 'windows', 'haiku']
    assert MANIFEST['haiku_packages'][0] == 'python3.14'


FILES = {'config.json': b'{"x": 1}', 'model.bin': bytes(range(256)) * 300}


class _Hub(BaseHTTPRequestHandler):
    served: dict = {}
    hits: list = []

    def do_GET(self):  # noqa: N802
        name = self.path.rsplit('/', 1)[-1]
        data = self.served.get(name)
        self.hits.append((name, self.headers.get('Range')))
        if data is None:
            self.send_error(404)
            return
        start = 0
        if self.headers.get('Range'):
            start = int(self.headers['Range'].split('=')[1].rstrip('-'))
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header('Content-Length', str(len(data) - start))
        self.end_headers()
        self.wfile.write(data[start:])

    def log_message(self, *args):
        pass


@pytest.fixture
def hub(monkeypatch, tmp_path):
    server = ThreadingHTTPServer(('127.0.0.1', 0), _Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Hub.served, _Hub.hits = dict(FILES), []
    pin = {'repo': 'Systran/faster-whisper-test', 'revision': 'a' * 40,
           'files': [[n, len(d), hashlib.sha256(d).hexdigest()] for n, d in FILES.items()]}
    monkeypatch.setitem(models.PINS, 'test', pin)
    monkeypatch.setenv('HF_ENDPOINT', f'http://127.0.0.1:{server.server_port}')
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path))
    yield tmp_path
    server.shutdown()


def test_downloads_checks_and_marks(hub):
    seen = []
    where = models.ensure('test', lambda done, total: seen.append((done, total)), lambda: False)
    assert where == hub / ADDON_ID / 'faster-whisper-test'
    assert {p.name: p.read_bytes() for p in where.iterdir() if not p.name.startswith('.')} == FILES
    assert models.present('test') and seen[-1][0] == seen[-1][1] == sum(len(d) for d in FILES.values())
    _Hub.hits.clear()
    models.ensure('test', lambda *a: None, lambda: False)
    assert _Hub.hits == []


def test_resumes_from_the_part_file(hub):
    where = hub / ADDON_ID / 'faster-whisper-test'
    where.mkdir(parents=True)
    (where / 'model.bin.part').write_bytes(FILES['model.bin'][:1000])
    assert models.missing_bytes('test') == sum(len(d) for d in FILES.values()) - 1000
    models.ensure('test', lambda *a: None, lambda: False)
    assert ('model.bin', 'bytes=1000-') in _Hub.hits and (where / 'model.bin').read_bytes() == FILES['model.bin']


def test_a_wrong_file_is_discarded(hub):
    _Hub.served['model.bin'] = b'x' * len(FILES['model.bin'])
    with pytest.raises(models.DownloadError, match='sha256'):
        models.ensure('test', lambda *a: None, lambda: False)
    assert not (hub / ADDON_ID / 'faster-whisper-test' / 'model.bin.part').exists() and not models.present('test')


def test_a_cancel_stops_the_download(hub):
    with pytest.raises(models.Cancelled):
        models.ensure('test', lambda *a: None, lambda: True)


def test_no_server_is_a_download_error(hub, monkeypatch):
    monkeypatch.setenv('HF_ENDPOINT', 'http://127.0.0.1:9')
    with pytest.raises(models.DownloadError):
        models.ensure('test', lambda *a: None, lambda: False)
