# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Subtitld live Whisper add-on (id realtimestt).

Produces `dist/realtimestt-addon/` — the launcher binary
(`realtimestt-addon`, `.exe` on Windows) plus faster-whisper, CTranslate2,
tokenizers and onnxruntime (Silero VAD), and the model pins. Communication is over stdio, so it's a
console app with no window.

    pip install -e '.[build]'
    pyinstaller pyinstaller.spec --noconfirm

The release workflow zips `dist/realtimestt-addon/` together with
`manifest.json`, `LICENSE`, and `README.md` — with the manifest at the archive
root, which is where Subtitld's installer reads it from.
"""

# ruff: noqa: F821  # PyInstaller injects Analysis/PYZ/EXE/COLLECT at runtime.

from __future__ import annotations

import importlib.util
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

SPEC_ROOT = Path(SPECPATH).resolve()

# faster-whisper (its Silero VAD ONNX model among its data) and CTranslate2
# load native libraries and data files lazily; collect them wholesale so
# nothing is missing at runtime.
BUNDLED_PACKAGES = ('faster_whisper', 'ctranslate2', 'tokenizers', 'onnxruntime')

# collect_all() only *warns* for a package that isn't installed, so a missing
# dependency used to produce a bundle that failed at runtime. Fail the build.
_missing = [pkg for pkg in BUNDLED_PACKAGES if importlib.util.find_spec(pkg) is None]
if _missing:
    raise SystemExit('pyinstaller.spec: not installed in the build env: '
                     + ', '.join(_missing) + " (pip install -e '.[build]')")

datas, binaries, hiddenimports = [], [], []
for pkg in BUNDLED_PACKAGES:
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        # Optional/transitive packages may not import on every platform;
        # PyInstaller resolves what it can.
        pass

datas.append((str(SPEC_ROOT / 'realtimestt_addon' / 'models.json'), 'realtimestt_addon'))

a = Analysis(
    [str(SPEC_ROOT / 'realtimestt_addon' / '__main__.py')],
    pathex=[str(SPEC_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # setuptools >= 81 no longer ships pkg_resources, and nothing here
        # needs it (webrtcvad only imports it on Python < 3.8). A runner can
        # still have an empty `pkg_resources` folder left by an older
        # setuptools; bundled, PyInstaller's pkg_resources runtime hook then
        # crashes before the add-on starts (seen on the macOS runner).
        'pkg_resources',
        # faster-whisper imports these, and the add-on stands in for both
        # (engine.py): it reads the host's WAVs and downloads models itself.
        'av', 'huggingface_hub',
        'torch', 'torchaudio', 'scipy', 'sympy',
        # No GUI toolkit is used — keep the bundle lean.
        'PySide6', 'PyQt6', 'PyQt5',
        'tkinter', 'Tkinter', '_tkinter',
        'matplotlib', 'pandas',
    ],
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='realtimestt-addon',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='realtimestt-addon',
)
