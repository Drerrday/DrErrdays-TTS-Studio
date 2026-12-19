"""Copy the two recognized Desktop assets once, leaving originals untouched."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import sys

from f5_local import ROOT, assets

LOCAL = ROOT/'models'/'JARVIS-F5'


def desktop():
    if sys.platform == 'win32':
        import ctypes
        path = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, path) == 0:
            return Path(path.value)
    return Path.home()/'Desktop'


def import_voice(source, target=LOCAL):
    if target.exists():
        assets(target)
        return True
    if not source.is_dir():
        return False
    files = assets(source)
    print('Copying JARVIS voice into models/JARVIS-F5...', flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp)/'voice'
        staged.mkdir()
        for file in files:
            shutil.copyfile(file, staged/Path(file).name)
        assets(staged)
        staged.rename(target)
    return True


if __name__ == '__main__':
    try:
        ready = import_voice(desktop()/'JARVIS-F5')
    except (OSError, ValueError) as error:
        print('Automatic import skipped.', error, 'Use F5 folder in Speech Studio.')
        ready = False
    sys.exit(0 if ready else 1)
