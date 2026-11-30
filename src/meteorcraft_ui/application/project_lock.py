"""Hold one cooperating writer lock per project until its session ends."""

import errno
import hashlib
import os
from pathlib import Path


class ProjectInUseError(OSError):
    pass


class ProjectLock:
    def __init__(self, path: Path):
        key = hashlib.sha256(os.path.normcase(path.name).encode("utf-8")).hexdigest()
        lock_path = path.with_name(f".meteorcraft-{key}.lock")
        if os.name == "nt":
            self._descriptor = self._lock_windows(lock_path)
        else:
            self._descriptor = self._lock_posix(lock_path)

    @staticmethod
    def _lock_windows(path: Path) -> int:
        # The CRT removes this file when Windows closes the handle, including
        # when the process exits unexpectedly.
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY
        try:
            return os.open(path, flags, 0o600)
        except FileExistsError as error:
            raise ProjectInUseError from error
        except PermissionError as error:
            if os.path.lexists(path):
                raise ProjectInUseError from error
            raise

    @staticmethod
    def _lock_posix(path: Path) -> int:
        import fcntl

        # Leave the inode in place so competing processes always lock the
        # same file. Closing the descriptor releases the advisory lock.
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(descriptor)
            if error.errno in (errno.EACCES, errno.EAGAIN):
                raise ProjectInUseError from error
            raise
        return descriptor

    def close(self) -> None:
        os.close(self._descriptor)
