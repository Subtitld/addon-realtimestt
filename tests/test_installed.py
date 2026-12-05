"""The add-on as installed from its release archive ($REALTIMESTT_TEST_BINARY).

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

Without $REALTIMESTT_TEST_BINARY these skip. The self-test needs no model;
the tests marked `weights` download tiny.en into $REALTIMESTT_TEST_MODELS_DIR
(once) and transcribe a recording and a stream.
"""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest
from conftest import JFK, Addon, bursts, stream

from realtimestt_addon import ADDON_ID
from realtimestt_addon.__main__ import _read_wav

BINARY = os.environ.get('REALTIMESTT_TEST_BINARY', '')
MODELS = os.environ.get('REALTIMESTT_TEST_MODELS_DIR', '')
pytestmark = pytest.mark.skipif(not BINARY, reason='REALTIMESTT_TEST_BINARY is not set')
needs_models = pytest.mark.skipif(not MODELS, reason='REALTIMESTT_TEST_MODELS_DIR is not set')
TINY = {'model': 'tiny.en', 'device': 'cpu', 'compute_type': 'int8'}


def test_version():
    out = subprocess.run([BINARY, '--version'], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.startswith(f'{ADDON_ID}-addon ')


def test_self_test():
    out = subprocess.run([BINARY, '--self-test'], capture_output=True, text=True, timeout=300,
                         stdin=subprocess.DEVNULL)
    assert out.returncode == 0, out.stderr[-3000:]
    assert 'self-test OK' in out.stderr


@pytest.mark.weights
@needs_models
def test_transcribes_and_streams(tmp_path):
    addon = Addon(tmp_path, binary=BINARY, timeout=1800, SUBTITLD_MODELS_DIR=MODELS)
    try:
        hello = addon.read()
        assert hello['addon'] == ADDON_ID
        addon.send({'id': 'a', 'type': 'asr.transcribe',
                    'params': {'audio_path': str(JFK), 'language': 'en', 'options': TINY}})
        frames = addon.until_terminal('a')
        assert frames[-1]['type'] == 'result', frames[-1]
        text = ' '.join(s['text'] for s in frames[-1]['data']['segments']).lower()
        assert 'country' in text
        audio = np.concatenate([_read_wav(str(JFK)), bursts([(1.5, False)])])
        frames = stream(addon, 's', audio, TINY)
        assert frames[-1]['type'] == 'result' and frames[-1]['data']['segments'], frames[-1]
    finally:
        assert addon.close() == 0
