"""Composite reviewed meteor signal on a same-seam, original-photo viewport."""
from pathlib import Path
from collections import OrderedDict
from threading import Lock

import numpy as np
import tifffile

from .display_color import display_pixels
from . import target_sky
from .formal_meteor_export import reviewed_plan, scaled_sources
from .panorama_encoding import _profile
from .preview_seams import PreviewSeams
from .project import signature
from .stitch_meteor import check, detail_record
from .stitch_meteor_layer import _resample, blend_signal, projected_box, straight_layer
from .viewport_renderer import ViewportRenderer


class MeteorBaseTiles:
    """Session-local 16-bit panorama pixels before meteor composition."""
    def __init__(self):
        self.lock = Lock()
        self.tiles = OrderedDict()
        self.limit = 48 * 1024**2

    def get(self, context, bounds):
        key = (context, bounds)
        with self.lock:
            value = self.tiles.get(key)
            if value is not None:
                self.tiles.move_to_end(key)
            return value

    def put(self, context, bounds, pixels):
        if pixels.nbytes > self.limit:
            return
        key = (context, bounds)
        with self.lock:
            self.tiles.pop(key, None)
            while self.tiles and sum(t.nbytes for t in self.tiles.values()) + pixels.nbytes > self.limit:
                self.tiles.popitem(last=False)
            self.tiles[key] = pixels.copy(order="C")


class MeteorViewportSource:
    def __init__(self, project, native_size=None, preview_seams=None, base_tiles=None, base_only=False,
                 layer_only=False):
        self.layer_only = layer_only
        self.plan = reviewed_plan(project, preview=True, base_only=base_only)
        metadata = project["meteorcraft_ui"]
        self.record = detail_record(metadata["selected_reference"], metadata.get("stitch_preview"))
        self.seams = preview_seams
        self.base_tiles = base_tiles
        # Historical records may lack a native size. The canvas can zoom to 8x.
        maximum = native_size or self.record.get("native_size") or tuple(8*n for n in self.plan.chart["size"])
        self.context = self.plan.composition, tuple(maximum), tuple(self.plan.paths)

    def current(self):
        try:
            return all(signature(s[0]) == s for s in self.plan.signatures)
        except OSError:
            return False

    def renderer(self, composition, size, paths):
        if composition != self.plan.composition or tuple(paths) != tuple(self.plan.paths) or not self.current():
            raise ValueError("整组合成的底图或原片已变化。")
        seams = self.seams
        if seams is None:
            archive = self.record.get("preview_ownership")
            data = None
            if archive:
                try:
                    if signature(archive[0]) == archive:
                        data = Path(archive[0]).read_bytes()
                except OSError:
                    pass  # The verified project-specific cache may still contain these seams.
            seams = PreviewSeams.restore(paths, composition, Path(self.record["image"]).read_bytes(), data)
            if archive and seams is None:
                raise ValueError("已采用底图的接缝不可用，显示普通合成预览。")
        from .viewport_renderer import for_presentation
        renderer = (seams.renderer(composition,size,paths) if seams is not None else
                    for_presentation(composition,size,paths,
                        lambda raw,dims,inputs: ViewportRenderer(raw,dims,inputs,cached_seams_only=True)))
        regions = []
        for path, model, polygons in scaled_sources(self.plan, size):
            entries = [(polygon, *projected_box(polygon, model, size)) for polygon in polygons]
            regions.append((path, model, [(polygon, low, high) for polygon, low, high in entries
                                          if np.all(high > low)]))
        with tifffile.TiffFile(paths[0]) as tif:
            _, name = _profile(tif.pages[0])
        adobe = name == "Adobe RGB (1998)"
        sky_transform = target_sky.coordinates(composition, size)

        def compose(base, bounds, profile, cancelled):
            x, y, right, bottom = bounds
            composite = base.copy()
            layer = np.zeros_like(base)
            for path, model, entries in regions:
                intersecting = [(polygon, (low, high)) for polygon, low, high in entries
                                if low[0] < right and high[0] > x and low[1] < bottom and high[1] > y]
                if not intersecting:
                    continue
                check(cancelled)
                with tifffile.TiffFile(path) as tif:
                    page = tif.pages[0]
                    source_icc, _ = _profile(page)
                    source = tifffile.memmap(path, mode="r") if page.is_memmappable else page.asarray()
                    for polygon, box in intersecting:
                        for (ys, xs), alpha, flux in _resample(
                                polygon, source, model, source_icc, profile, adobe, size, cancelled,
                                clip=bounds, box=box):
                            area = np.s_[ys.start-y:ys.stop-y, xs.start-x:xs.stop-x]
                            alpha, flux = target_sky.clip_signal(self.plan.sky, sky_transform, (ys, xs), alpha, flux)
                            blend_signal(base[area], composite[area], layer[area], alpha, flux, adobe)
                    del source
            if not self.current():
                raise ValueError("流星原片或底图已变化。")
            if self.layer_only:
                straight_layer(base, composite, layer)
                return display_pixels(layer, False, profile)
            return display_pixels(composite, False, profile)

        renderer.composite_window = compose
        renderer.base_tiles = self.base_tiles
        renderer.base_signature = tuple(self.record["image_signature"])
        return renderer
