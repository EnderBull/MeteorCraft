"""Exercise external-native, resized and untagged TIFF delivery without a stitch."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align import formal_meteor_export as formal, project, target_sky
from meteor_align.display_color import display_pixels
from meteor_align.panorama_output import normalize
from meteor_align.stitch_meteor import base_identity
from meteor_align.stitch_meteor_layer import preview_composite


class ExternalLayerExportTests(unittest.TestCase):
    def test_roundtrip_mask_trim_alpha_and_native_or_custom_width(self):
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(root / "settings")}), \
                    patch.object(formal.stitch, "render_export", side_effect=AssertionError("unexpected stitch")):
                self._verify_pair(root)

    def test_premultiplied_base_in_preview_and_formal_layers(self):
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            self._verify_pair(Path(directory).resolve(), associated=True)

    def _verify_pair(self, root, *, associated=False):
        width, height = 81, 64
        size = [width, height]
        source, target = root / "source.tif", root / "external.tif"
        source_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        # Same RGB colorants and TRC, with a third-party profile description.
        icc = source_icc.replace("sRGB built-in".encode("utf-16be"), "Other RGB ICC".encode("utf-16be"))
        base = np.full((height, width, 4), 60, np.uint8)
        base[..., 3] = 255
        base[:, 20:22, 3] = 0
        base[:, 22, 3] = 130
        photo = np.full((height, width, 3), 12000, np.uint16)
        photo[30:33, 16:50] = 50000
        tifffile.imwrite(source, photo, photometric="rgb", iccprofile=source_icc)
        stored = base.copy()
        if associated:
            base[:, 20:22, :3] = 0
            base[:, 22, 3] = 85  # 60 at one-third opacity is stored exactly as 20.
            stored = base.copy()
            stored[..., :3] = base[..., :3].astype(np.uint16) * base[..., 3:] // 255
        tifffile.imwrite(target, stored, photometric="rgb", extrasamples="assocalpha" if associated else "unassalpha",
                         iccprofile=icc, compression="deflate", tile=(32, 32), predictor=True)
        stamp = project.signature(target)
        chart = dict(kind=0, center=[40, 31.5], scale=40, size=size, pose=np.eye(3).tolist(),
                     image_signature=stamp, verification=dict(training_stars=40, holdout_stars=11,
                                                              holdout_median_px=.1, holdout_p95_px=.18))
        record = dict(image=str(target), flavor="external", size=size, dependencies=[],
                      image_signature=stamp, external_chart=chart)
        sky = np.full((height, width), 255, np.uint8)
        sky[:, 30:34] = 0
        matte = target_sky.reviewed_mask(record, target_sky.png_bytes(sky))
        camera = dict(size=size, kind="rectilinear", params=[0]*8, focal=40, orientation=np.eye(3).tolist())
        candidate = dict(id="M1", source=[[14,27],[58,27],[58,35],[14,35]], decision="accepted",
                         outline=[[14,27],[42,27],[42,35],[14,35]])
        model = dict(chart=chart, camera=camera, candidates=[candidate], base_identity=base_identity(record,chart,[stamp]))
        row = dict(id="frame", usage="meteor", path=str(source), binding=project.binding(source,target),
                   stitch_alignment=model)
        scene = dict(schema_version=1, sources=[row], reference=str(target),
                     meteorcraft_ui=dict(selected_reference=record, target_sky_mask=matte))
        document = root / "project.json"
        project.save_project(document, scene)
        restored = project.load_project(document)
        self.assertEqual(restored["sources"][0]["stitch_alignment"], model)
        plan = formal.plan_export(restored, root)
        self.assertEqual(plan.native_size, tuple(size))
        preview = preview_composite(restored, lambda: False)
        from meteor_align.meteor_viewport import MeteorViewportSource
        detail = MeteorViewportSource(restored)
        self.assertEqual(detail.context, (None, tuple(size), (target,)))
        for bits, custom_width in ((16, None), (8, None), (16, 56)):
            with self.subTest(bits=bits, width=custom_width):
                options = normalize({"bits": bits, "width": custom_width})
                output = formal.export_pair(plan, options, root, None, lambda _:None, lambda:False, include_base=True)
                arrays = []
                for name in ("全景底图", "流星透明层", "流星合成图"):
                    with tifffile.TiffFile(output/f"{name}.tif") as tif:
                        page = tif.pages[0]
                        self.assertEqual(page.bitspersample, bits)
                        self.assertEqual(page.tags[34675].value, icc)
                        self.assertEqual(tuple(map(int, page.extrasamples)), (2,))
                        self.assertEqual(page.shape, (round((custom_width or width)*height/width), custom_width or width, 4))
                        arrays.append(page.asarray())
                background, layer, composite = arrays
                if bits == 16:
                    renderer = detail.renderer(None, composite.shape[1::-1], (target,))
                    # Across clear pixels, partial alpha, the sky mask and a trimmed meteor.
                    box = (9, 11, 48, 37)
                    with patch.object(tifffile.TiffPage, "asarray", side_effect=AssertionError("full TIFF decode")):
                        bounds, pixels = renderer.render(None, box, lambda: False)
                    self.assertEqual(box, bounds)
                    expected = display_pixels(composite[11:37,9:48], False, icc)
                    np.testing.assert_allclose(pixels, expected, rtol=0, atol=int(bool(custom_width)))
                maximum = (1 << bits) - 1
                alpha = layer[..., 3:] / maximum
                self.assertTrue(alpha.any())
                np.testing.assert_array_equal(composite[..., 3], background[..., 3])
                recomposed = np.rint(background[..., :3]*(1-alpha) + layer[..., :3]*alpha)
                np.testing.assert_array_equal(recomposed, composite[..., :3])
                if not custom_width:
                    expected = base.astype(background.dtype)*(257 if bits==16 else 1)
                    np.testing.assert_array_equal(background, expected)
                    self.assertFalse(alpha[:,20:23].any())
                    self.assertFalse(alpha[:,30:34].any())
                    self.assertFalse(alpha[:,44:].any())
                    if bits == 16:
                        np.testing.assert_array_equal(preview, display_pixels(composite,False,icc))

    def test_untagged_rgb_and_rounded_height_scaling(self):
        from meteor_align.external_tiff import prepare_base
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory).resolve()
            rgb = np.full((65, 121, 3), 31119, np.uint16)
            path = root/"rgb.tif"
            tifffile.imwrite(path, rgb, photometric="rgb", metadata=None)
            prepare_base(path, root/"resized.tif", (60,32), root, lambda:False)
            with tifffile.TiffFile(root/"resized.tif") as tif:
                self.assertNotIn(34675, tif.pages[0].tags)
                rgba = tif.asarray()
            np.testing.assert_array_equal(rgba[..., :3], 31119)
            np.testing.assert_array_equal(rgba[..., 3], 65535)
