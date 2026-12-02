"""Bound retained Hα preview analysis by bytes and entry count."""
from collections import OrderedDict
from dataclasses import fields, is_dataclass
from threading import Lock

import numpy as np


def _size(value):
    if isinstance(value, np.ndarray):
        return value.nbytes
    if is_dataclass(value):
        return sum(_size(getattr(value, item.name)) for item in fields(value))
    return 0


class PreviewCache:
    def __init__(self, max_bytes=192 * 1024**2):
        self.max_bytes = max_bytes
        self._used = 0
        self._items = OrderedDict()
        self._lock = Lock()

    def get(self, key, build):
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key][0]
        # Building can be expensive and cancellable. Other jobs may use the cache meanwhile.
        value = build()
        size = _size(value)
        if size <= self.max_bytes:
            with self._lock:
                if key not in self._items:
                    while self._used + size > self.max_bytes or len(self._items) >= 96:
                        _, (_, removed) = self._items.popitem(last=False)
                        self._used -= removed
                    self._items[key] = value, size
                    self._used += size
        return value
