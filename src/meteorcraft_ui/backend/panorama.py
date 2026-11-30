"""Shared project services and output-directory verification."""
from .preparation import _plain_path


class PanoramaBackend:
    def __init__(self, root, modules, preparation):
        self.root = root
        self.preparation = preparation
        self.project = modules["project"]
        self.runtime = modules["runtime"]
        self.projection = modules["local_projection"]
        self.target = modules["panorama_target"]
        self.geometry = modules["review_geometry"]
        self.final_export = modules["final_export"]


    def _check_root(self, request, output, kinds):
        path = request["path"]
        expected = path.with_name(path.stem + "_files") / "outputs"
        for part in (expected.parent, expected, output):
            _plain_path(part)
        kinds = (kinds,) if isinstance(kinds, str) else kinds
        if output.parent != expected or not output.is_dir() or not output.name.startswith(
            tuple(kind + "-" for kind in kinds)
        ):
            raise ValueError("全景任务目录与当前工程不一致。")
