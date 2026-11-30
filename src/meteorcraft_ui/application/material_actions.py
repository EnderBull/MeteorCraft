"""Material maintenance and cloning of referenced project files."""

import copy
import json
import os
import shutil
import stat
from pathlib import Path

from ..backend.preparation import _plain_path, mapping
from .preparation import preparation_inputs_digest


_RELATIVE_PATHS = frozenset({
    "reference", "path", "original_path", "origin", "output", "formal_output", "recipe", "plan",
    "probability_folder", "image", "before_image", "coverage_image", "prepared_recipe", "source_image",
})


def replace_material_path(backend, source, path, sources):
    """Check TIFF geometry and current selection bounds before binding the new path."""
    signature = backend.signature(path)
    scanned = backend.scan_materials([path])
    if scanned["issues"]:
        raise ValueError(scanned["issues"][0]["reason"])
    new = scanned["items"][0]
    size = [new["width"], new["height"]]
    old = Path(source["path"])
    if old.is_file():
        previous = backend.scan_materials([old])
        if previous["issues"]:
            raise ValueError(f"无法核对原照片尺寸：{previous['issues'][0]['reason']}")
        item = previous["items"][0]
        old_size = [item["width"], item["height"]]
    else:
        old_size = (source.get("image_size")
                    or (source.get("astrometry") or {}).get("report", {}).get("size"))
    if not isinstance(old_size, (list, tuple)) or len(old_size) != 2:
        raise ValueError("工程没有记录原图尺寸，无法安全保留选区。请作为新素材导入。")
    if list(old_size) != size:
        raise ValueError("新旧图像尺寸不同，请选择移动后的同一张照片。")
    if any(os.path.normcase(item["path"]) == os.path.normcase(new["path"])
           for item in sources if item["id"] != source["id"]):
        raise ValueError("该照片已在工程中。")
    if any(not (-.5 <= x <= size[0] - .5 and -.5 <= y <= size[1] - .5)
           for polygon in source["polygons"] for x, y in polygon):
        raise ValueError("现有选区超出照片尺寸，请核对原文件。")
    if backend.signature(new["path"]) != signature:
        raise ValueError("核对期间照片已变化，请重试。")
    return dict(path=new["path"], image_size=size, bit_depth=new["bit_depth"]), signature




class SidecarCopy:
    """Copy referenced sidecar trees and rebind their paths and signed evidence."""

    def __init__(self, original_path, target_path, stage, backend, sources):
        self.original = original_path
        self.old = original_path.with_name(original_path.stem + "_files")
        self.new = target_path.with_name(target_path.stem + "_files")
        self.stage = stage
        self.backend = backend
        self.sources = {Path(item[key]) for item in sources for key in ("path", "original_path") if item.get(key)}
        self.files = {}
        self.folders = set()
        self.documents = {}
        self._written = set()
        self._rewriting = set()

    def _relative(self, path):
        if path in self.sources or not path.is_relative_to(self.old):
            return None
        if path.resolve() != path:
            raise ValueError(f"配套文件不能经由目录联接或符号链接：{path}")
        return path.relative_to(self.old)

    def _path(self, value, base, known=False):
        path = Path(value)
        if path.is_absolute():
            return path
        if known and path.drive == "" and path.root == "":
            candidate = (base / path).resolve()
            if candidate.exists() or path.suffix.lower() in {".tif", ".tiff", ".json", ".npy", ".png", ".jpg", ".npz"}:
                return candidate
        return None

    @staticmethod
    def _signature(value):
        return (isinstance(value, list) and len(value) == 3 and isinstance(value[0], str)
                and type(value[1]) is int and type(value[2]) is int)

    def _visit(self, value, base, key="", *, project=False):
        if isinstance(value, dict):
            for name, child in value.items():
                yield from self._visit(child, base, name, project=project)
        elif isinstance(value, list):
            if self._signature(value):
                if path := self._path(value[0], base, True):
                    yield path
            else:
                for child in value:
                    yield from self._visit(child, base, key, project=project)
        elif isinstance(value, str) and value:
            if path := self._path(value, base, project and key in _RELATIVE_PATHS | {"recipe_roots"}):
                yield path

    def _gather(self, path):
        relative = self._relative(path)
        if not relative or relative == Path("."):
            return
        # A recipe can address adjacent reports and masks by filename. Copy the
        # containing output bundle, excluding unrelated jobs and task history.
        if relative.parts[0] == "outputs":
            if len(relative.parts) < 2:
                return
            root = self.old.joinpath(*relative.parts[:2])
        elif relative.parts[0] == "panoramas":
            root = path
        elif relative.parts[0] == "task-history":
            return
        else:
            root = self.old / relative.parts[0]
        if root in self.folders:
            return
        self.folders.add(root)
        self._walk(root, root=True)

    def _walk(self, path, *, root=False):
        _plain_path(path)
        try:
            info = path.stat()
        except FileNotFoundError:
            if root:
                return
            raise
        if path in self.sources:
            return
        if stat.S_ISDIR(info.st_mode):
            (self.stage / path.relative_to(self.old)).mkdir(parents=True, exist_ok=True)
            for child in path.iterdir():
                self._walk(child)
        elif stat.S_ISREG(info.st_mode):
            self.files[path] = self.backend.signature(path)
            if path.suffix.lower() == ".json":
                self.documents[path] = json.loads(path.read_text(encoding="utf-8-sig"))
        else:
            raise ValueError(f"配套文件格式不受支持：{path}")

    def _map(self, path):
        relative = self._relative(path)
        return self.new / relative if relative is not None else path

    def _rewrite(self, value, base, key="", *, project=False):
        if isinstance(value, dict):
            return {name: self._rewrite(child, base, name, project=project) for name, child in value.items()}
        if isinstance(value, list):
            if self._signature(value):
                path = self._path(value[0], base, True)
                if path is None:
                    return value
                target = self._map(path)
                if target != path and path in self.files:
                    if self._written_signature_matches(path, value):
                        copied = self.stage / path.relative_to(self.old)
                        return [str(target), *self.backend.signature(copied)[1:]]
                    # A stale signature must never become valid because of copying.
                    return [str(target), -1, -1]
                return [str(target), *value[1:]]
            return [self._rewrite(child, base, key, project=project) for child in value]
        if isinstance(value, str) and value:
            path = self._path(value, base, project and key in _RELATIVE_PATHS | {"recipe_roots"})
            if path is not None:
                return str(self._map(path))
        return value

    def _written_signature_matches(self, path, signed):
        if self.files[path] != [str(path), *signed[1:]]:
            return False
        if path in self.documents:
            self._rewrite_file(path)
        return True

    def _rewrite_file(self, path):
        if path in self._written:
            return
        if path in self._rewriting:
            raise ValueError(f"配套 JSON 含循环文件签名：{path}")
        self._rewriting.add(path)
        document = self.documents[path]
        rebound = self._rewrite(document, path.parent, project=isinstance(document, dict)
                                and document.get("schema_version") == 1 and "sources" in document)
        if rebound != document:
            self.backend.save(self.stage / path.relative_to(self.old), rebound)
        self._rewriting.remove(path)
        self._written.add(path)

    def prepare(self, document):
        if self.old.exists() or self.old.is_symlink():
            _plain_path(self.old)
        # Only active application records can introduce sidecar dependencies.
        fields = ("sources", "reference", "reference_astrometry", "groups", "auto_attempts_v2")
        live = {key: document[key] for key in fields if key in document}
        metadata = mapping(document.get("meteorcraft_ui"))
        live["meteorcraft_ui"] = {key: metadata[key] for key in ("selected_reference", "generated_reference", "meteor_review", "stitch_preview")
                                  if key in metadata}
        for path in self._visit(live, self.original.parent, project=True):
            self._gather(path)
        visited = set()
        while remaining := self.documents.keys() - visited:
            for file in remaining:
                content = self.documents[file]
                is_project = isinstance(content, dict) and content.get("schema_version") == 1 and "sources" in content
                for path in self._visit(content, file.parent, project=is_project):
                    self._gather(path)
                visited.add(file)

        size = sum(signature[1] for signature in self.files.values())
        if size >= shutil.disk_usage(self.stage).free:
            raise ValueError(f"保存位置空间不足。配套文件需要约 {size / 1_000_000:,.0f} MB。")
        for path in self.files:
            target = self.stage / path.relative_to(self.old)
            target.parent.mkdir(parents=True, exist_ok=True)
            _plain_path(path)
            shutil.copy2(path, target)
            if self.backend.signature(path) != self.files[path]:
                raise ValueError(f"复制期间配套文件已变化：{path}")
        for path in self.documents:
            self._rewrite_file(path)
        return self._rewrite(copy.deepcopy(document), self.original.parent, project=True)
