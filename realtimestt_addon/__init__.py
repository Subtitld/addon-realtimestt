"""Subtitld RealtimeSTT add-on: live and file speech-to-text with faster-whisper.

The package exists so the entry-point can be invoked both directly
(`python -m realtimestt_addon`, useful for development) and as a frozen
PyInstaller binary (`realtimestt-addon`).
"""

__version__ = '26.12.1'
# Dotless id — matches the Subtitld add-on catalog convention (asset names are
# `<id>-<version>-<platform>.zip`, and the catalog's parser rejects dots).
ADDON_ID = 'realtimestt'
PROTOCOL_VERSION = 1
