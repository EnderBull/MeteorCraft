<p align="center"><img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="72" height="72" alt="MeteorCraft" /></p>
<h1 align="center">MeteorCraft</h1>

<p align="center">Milky Way panoramas and meteor compositing</p>
<p align="center">
  <strong>English</strong> · <a href="./README.zh-CN.md">简体中文</a>
</p>

MeteorCraft is a Windows desktop application for nightscape and astrophotographers. You can stitch Milky Way panoramas, align meteors captured across different frames onto the same sky, and export the panorama base, transparent meteor layer, and final composite separately. The workspace defaults to dark mode. Select a light theme under Settings and Help → Appearance → Theme. Original files remain strictly read-only, and the entire workflow runs locally offline.

## Showcase

<img src="./docs/images/panorama-meteor-composite.jpg" width="100%" alt="Milky Way and meteor trails above the stone pillars in Dunhuang" />

*A real 360° Milky Way panorama with meteors aligned and composited in MeteorCraft (sample footage courtesy of Roger_Niu).*

| 100% Detail · Star Alignment & Blending (Before / After) | 100% Detail · Foreground Sky Mask Occlusion (Before / After) |
| --- | --- |
| ![Base star field on the left and aligned meteor composite on the right](./docs/images/meteor-blend-100pct.jpg) | ![Two meteor trails crossing foreground pillars on the left and masked by the pillars on the right](./docs/images/meteor-occlusion-100pct.jpg) |

## Download & Install (Recommended)

Download the standalone Windows 64-bit installer **`MeteorCraft-1.1.2-windows-x64.msi`** from the **[Releases](https://github.com/menh6306-cyber/MeteorCraft/releases)** page. Double-click the installer to install **MeteorCraft 1.1.2** with its bundled Python, Qt, stitching tools, and runtime resources. Setup creates shortcuts in the Start menu and on the Desktop. This release is unsigned.

Each release includes `SHA256SUMS.txt`. Open PowerShell in your download folder and run the following command to compare the hash against the corresponding MSI entry:

```powershell
Get-FileHash .\MeteorCraft-1.1.2-windows-x64.msi -Algorithm SHA256
```

## Key Features

1. **Asset & Project Management**: Supports developed 8-bit and 16-bit RGB TIFF files, imported separately as panorama base frames or meteor frames. Relink moved source files anytime; project snapshots and recoverable task checkpoints let you resume after interruptions.
2. **Nightscape Panorama Stitching**: Supports both partial panoramas and 360° panoramas with automatic projection recommendations or manual overrides, plus composition and rotation adjustments. Automatic seam finding and partitioned multiband blending help minimize visible seams. Export standalone panoramas as TIFF, PNG, or JPEG (16-bit LZW BigTIFF for large outputs).
3. **Meteor Alignment & Compositing**: Uses star catalogs and plate-solving to map meteor frames accurately onto the sky. Review bright-trail candidates individually, keep or reject in bulk, draw manual polygons for missed trails, and fine-tune expansion and feathering. AI sky masking handles foreground obstructions with DirectML GPU acceleration and automatic CPU fallback.
4. **High-Resolution Detail Inspection**: Smoothly displays the current preview while zooming with the mouse wheel, then renders full-resolution patches directly from original files once settled. Hold on the panorama canvas to inspect native 50% detail. Canvas shortcuts include `F` (expand/collapse), `0` (fit to window), `1` (100% pixels), and holding `Space` on meteor source frames to temporarily hide overlays.
5. **Lossless Layered Export**: Export the panorama base (preserving transparent gaps), a combined transparent meteor layer, and the full composite on a matching canvas in a single pass. 16-bit TIFF output is ready for further color grading and layered editing.

## Highlights & 5-Step Workflow

Projects store asset paths, composition settings, and review decisions so you can save and resume editing anytime; uncovered areas remain transparent. If you only need a stitched panorama, you can export directly at Step 2.

| Step | Action |
| --- | --- |
| 1. Import | Create a project and import base TIFFs and meteor TIFFs separately. |
| 2. Stitch | Choose partial or 360° panorama, generate a preview, inspect stars and seams, adjust framing, and adopt the base. |
| 3. Align | Solve star alignment and detect bright-trail candidates on the Meteors page. |
| 4. Review | Keep, reject, or manually add trails, inspect the group composite preview, and zoom in to verify placement and masking. |
| 5. Export | Choose bit depth, resolution, output folder, and desired layers, then export. |

## Hα alignment and blending (source build)

Open a project and choose **Hα 对齐与叠加** in the sidebar. Use an external RGB TIFF or the project's adopted panorama as the fixed canvas. For a project panorama, MeteorCraft renders the adopted composition at native resolution on first use. The Hα workflow accepts 8-bit and 16-bit integer TIFFs. RGB TIFFs with a transparency channel must use straight (unassociated) alpha.

Add Hα TIFFs from different sky regions and register them in one batch. Each image uses its red channel or its original monochrome channel. Automatic registration checks star identities against neighboring stars. If several initial placements are close, it checks each against the image data. Ambiguous placements can be resolved with manual star pairs. When enough pairs are available, it compares the initial geometry with a locally corrected warp using held-out stars. Click one aligned thumbnail to inspect its coverage and 95th-percentile error. Click a point within the coverage and use **原像素闪烁** to check whether the stars jump between frames at native resolution. The checkbox on each thumbnail controls whether that image participates in the blend. Failed images can be retried or matched manually. An image already registered to the exact canvas can use the identity mapping.

Export each aligned image as a 16-bit grayscale TIFF with transparency for placement in a layer editor. Alternatively, preview and export a composite with adjustable strength, star protection and a region or sky mask. The base geometry stays fixed for both outputs.

## Running from Source & Packaging

Prepare 64-bit Python 3.10 on Windows x64, then run the following from the repository root:

```powershell
py -3.10-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe launch.py --check
.\.venv\Scripts\python.exe launch.py
```

`--check` verifies the Python interpreter, Qt bindings, and backend entry points. Star catalogs and models for source runs are prepared separately: run `.\.venv\Scripts\python.exe scripts/prepare_resources.py` once with internet access to download and verify them against the manifest. Stitching also requires Hugin 2026 and Enblend—see the [Resources & Sources Manifest](docs/development/第三方来源与资源清单.md) and [Windows Build Guide](packaging/windows/README.md) for tool paths and frozen dependencies.

To build the MSI installer, use the designated 64-bit CPython 3.10.20 environment to freeze inputs with `packaging/windows/freeze.py`, then run `recipe/make_msi.py` inside the frozen output directory.

## Third-Party Projects & Acknowledgments

Thanks to the authors and maintainers of Hugin, Enblend, Qt, PyQt, OpenCV, sky segmentation, and star catalog projects. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for a license summary, and the [Detailed Manifest](docs/development/第三方来源与资源清单.md) for component versions, data sources, and resource checksums.
