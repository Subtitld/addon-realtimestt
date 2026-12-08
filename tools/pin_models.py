"""Pin the faster-whisper models the add-on offers: realtimestt_addon/models.json.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

For each model, the Hugging Face repository's current revision, and every file
the model needs with its size and sha256 (Git LFS gives it for the large
files; the small ones are downloaded and hashed). The add-on downloads exactly
these, at that revision, and checks each file.

    python tools/pin_models.py
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'realtimestt_addon' / 'models.json'
API = 'https://huggingface.co/api/models'
SIZES = ('tiny', 'base', 'small', 'medium', 'large-v3', 'tiny.en', 'base.en', 'small.en', 'medium.en')
# What faster-whisper reads from a model folder.
NEEDED = {'model.bin', 'config.json', 'tokenizer.json', 'vocabulary.txt', 'vocabulary.json',
          'preprocessor_config.json'}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'subtitld'}), timeout=60) as r:
        return r.read()


def main() -> None:
    models = {}
    for size in SIZES:
        repo = f'Systran/faster-whisper-{size}'
        revision = json.loads(get(f'{API}/{repo}'))['sha']
        tree = json.loads(get(f'{API}/{repo}/tree/{revision}'))
        files = []
        for entry in sorted(tree, key=lambda e: e['path']):
            if entry['type'] != 'file' or entry['path'] not in NEEDED:
                continue
            lfs = entry.get('lfs')
            if lfs:
                sha = lfs['oid']
            else:
                sha = hashlib.sha256(get(f'https://huggingface.co/{repo}/resolve/{revision}/{entry["path"]}')).hexdigest()
            files.append([entry['path'], entry['size'], sha])
        models[size] = {'repo': repo, 'revision': revision, 'files': files}
        print(f'{size}: {revision[:10]} {sum(f[1] for f in files) / 1e6:.0f} MB, {[f[0] for f in files]}')
    OUT.write_text(json.dumps(models, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
