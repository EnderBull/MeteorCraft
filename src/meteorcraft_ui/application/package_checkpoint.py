"""Rebind validated export checkpoint keys when their workspace paths change."""

import hashlib
import json
import re


_JOB = re.compile(r"export_run-[a-f0-9]{32}")
_ROWS = {"request.json", "checkpoint.json", *(f"slot-{index}.json" for index in range(3))}


def _binding_key(binding):
    # LocalCheckpoint's request, pointer and slot share this digest.
    return hashlib.sha256(json.dumps(binding, sort_keys=True).encode("utf-8")).hexdigest()


class CheckpointKeys:
    def __init__(self, root):
        self.root = root
        self.keys = {}

    def remap(self, path, original, rebound, map_binding):
        if not isinstance(original, dict) or "key" not in original or path.name not in _ROWS:
            return rebound
        parts = path.relative_to(self.root).parts
        if len(parts) != 4 or parts[0] != "outputs" or not _JOB.fullmatch(parts[1]) or parts[2] != "checkpoints":
            return rebound
        folder = path.parent
        if folder not in self.keys:
            try:
                request = json.loads((folder / "request.json").read_bytes())
            except (FileNotFoundError, ValueError, UnicodeError):
                request = None  # An interrupted job can lack a usable checkpoint.
            keys = None
            if isinstance(request, dict) and isinstance(request.get("binding"), dict):
                old = _binding_key(request["binding"])
                if old == request.get("key"):
                    keys = old, _binding_key(map_binding(request["binding"]))
            self.keys[folder] = keys
        keys = self.keys[folder]
        if keys and original["key"] == keys[0]:
            return {**rebound, "key": keys[1]}
        return rebound
