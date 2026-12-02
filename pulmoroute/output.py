"""Private, exclusively created local artifacts."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def private_directory(path):
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError(f"Use a private output directory with mode 0700: {path}")


@contextmanager
def local_output(target, mode):
    kwargs = {} if "b" in mode else {"encoding": "utf-8", "newline": ""}
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with NamedTemporaryFile(mode, dir=target.parent, delete=False, **kwargs) as temporary:
        path = Path(temporary.name)
        try:
            yield temporary
            temporary.flush()
            os.fsync(temporary.fileno())
            os.link(path, target)
        finally:
            path.unlink(missing_ok=True)
