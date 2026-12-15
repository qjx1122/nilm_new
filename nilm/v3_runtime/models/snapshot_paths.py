"""Filesystem-only snapshot path handling, including Windows extended paths."""
import ntpath
import os
from pathlib import Path


def extended_path_string(path, windows=None):
    text = os.fspath(path)
    if not (os.name == 'nt' if windows is None else windows):
        return text
    text = ntpath.abspath(text).replace('/', '\\')
    if text.startswith('\\\\?\\'):
        return text
    if text.startswith('\\\\'):
        return '\\\\?\\UNC\\' + text[2:]
    return '\\\\?\\' + text


def io_path(path):
    return Path(extended_path_string(path))


def prepare_write(path):
    """Fail before training on permissions, missing drive, or unusable file path."""
    path = io_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError('Snapshot already exists; use a new batch cache')
    probe = path.with_suffix('.probe')
    created = False
    try:
        with probe.open('xb'):
            created = True
    except OSError as exc:
        raise OSError('Snapshot write preflight failed; use a short writable output root: '+str(path)) from exc
    finally:
        if created:
            probe.unlink()
    return path
