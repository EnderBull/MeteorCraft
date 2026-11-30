"""Opt-in Lensfun seed for controlled desktop experiments; no runtime dependency."""
import hashlib
import math
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import tifffile
from scipy.optimize import brentq


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def identity(value):
    return " ".join(str(value).strip().casefold().split())


def check_xmp(packet):
    """A positive edit record overrides an otherwise eligible file certificate."""
    if not packet:
        return
    fields = {}
    for node in ET.fromstring(packet).iter():
        fields.update(node.attrib)
        if node.text and node.text.strip():
            fields[node.tag] = node.text.strip()
    aux = "{http://ns.adobe.com/exif/1.0/aux/}"
    crs = "{http://ns.adobe.com/camera-raw-settings/1.0/}"
    applied = fields.get(aux + "DistortionCorrectionAlreadyApplied", "").lower()
    manual = float(fields.get(crs + "LensManualDistortionAmount", 0))
    enabled = fields.get(crs + "LensProfileEnable", "").lower() in {"1", "true"}
    strength = float(fields.get(crs + "LensProfileDistortionScale", 100))
    require(applied not in {"1", "true"} and manual == 0 and not (enabled and strength != 0),
            "TIFF records distortion correction")


def photo(path, attestations):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        tags = page.tags
        exif = tags.valueof("ExifTag", {}) or {}
        focal = exif.get("FocalLength") or tags.valueof("FocalLength")
        lens = exif.get("LensModel") or tags.valueof("LensModel")
        maker = tags.valueof("Make")
        camera = tags.valueof("Model")
        require(maker and camera and focal and lens, "incomplete EXIF")
        require(tags.valueof("Orientation", 1) == 1, "unsupported orientation")
        if isinstance(focal, tuple):
            focal = focal[0] / focal[1]
        width, height = page.imagewidth, page.imagelength
        lens_make = exif.get("LensMake") or tags.valueof("LensMake") or ""
        check_xmp(tags.valueof(700))
    require(attestations, "unverified TIFF")
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        key = digest.hexdigest()
    proof = attestations.get(key, {})
    require(proof.get("correction") == "uncorrected", "corrected or unverified TIFF")
    require(proof.get("full_frame") is True and proof.get("projection") == "rectilinear"
            and proof.get("mount"), "unverified geometry")
    return (identity(maker), identity(camera), identity(lens), identity(lens_make),
            float(focal), width, height, identity(proof["mount"]))


def names(node, tag):
    return {identity(el.text) for el in node.findall(tag) if el.text}


def matches_image(line, path):
    name = re.search(rb' n"([^"]+)"\s*$', line)
    if name:
        for codec in (("utf8", "mbcs") if os.name == "nt" else ("utf8",)):
            try:
                candidate = Path(name[1].decode(codec))
                if candidate.is_absolute() and candidate == path:
                    return True
            except UnicodeDecodeError:
                continue
    return False


def measured_range(rows, focal):
    """The native interpolator clamps to an endpoint outside measured coverage."""
    samples = sorted(float(r.attrib["focal"]) for r in rows)
    models = {r.attrib["model"] for r in rows}
    require(len(models) == 1 and models <= {"ptlens", "poly3"}, "unsupported model")
    require(len(set(samples)) == len(samples) and samples[0] <= focal <= samples[-1],
            "outside measured focal range or duplicate calibration")
    return samples, models


def profile(lf, info):
    maker, camera, lens, lens_make, focal, width, height, mount = info
    directory = Path(lf.__file__).parent / "db_files"
    cameras, lenses = [], []
    for file in directory.glob("*.xml"):
        root = ET.parse(file).getroot()
        cameras.extend(el for el in root.findall("camera") if maker in names(el, "maker")
                       and camera in names(el, "model") and mount in names(el, "mount"))
        lenses.extend((file, el) for el in root.findall("lens") if lens in names(el, "model")
                      and mount in names(el, "mount") and (not lens_make or lens_make in names(el, "maker")))
    require(len(cameras) == len(lenses) == 1, "no unique exact body/lens/mount")
    file, entry = lenses[0]
    crop = float(cameras[0].findtext("cropfactor"))
    require(abs(crop - float(entry.findtext("cropfactor"))) < 1e-6, "crop mismatch")
    aspect = entry.findtext("aspect-ratio", "3:2").split(":")
    ratio = float(aspect[0]) / (float(aspect[1]) if len(aspect) == 2 else 1)
    require(abs(max(width,height)/min(width,height) - ratio) < .01, "aspect mismatch")
    groups = [g for g in entry.findall("calibration") if g.find("distortion") is not None]
    require(len(groups) == 1 and not groups[0].attrib, "ambiguous calibration")
    rows = groups[0].findall("distortion")
    require(not any(groups[0].find(tag) is not None for tag in
                    ("crop", "real-focal-length", "field_of_view")), "unsupported crop or focal calibration")
    samples, models = measured_range(rows, focal)
    db = lf.Database(paths=[str(file)], load_common=False, load_bundled=False)
    matches = [obj for obj in db.lenses if identity(obj.model) in names(entry,"model")
               and identity(obj.maker) in names(entry,"maker") and mount in map(identity,obj.mounts)]
    require(len(matches) == 1, "ambiguous library match")
    obj = matches[0]
    require(obj.type.name == "RECTILINEAR" and obj.center_x == obj.center_y == 0, "unsupported optics")
    interp = obj.interpolate_distortion(focal)
    require(interp and interp.model.name.lower() in models and abs(interp.focal-focal)<1e-4,
            "unsupported focal interpolation")
    return db, obj, crop, samples


def convert(lf, lens, crop, focal, width, height, hfov):
    modifier = lf.Modifier(lens, crop, width, height)
    modifier.initialize(focal, 8., scale=1., flags=lf.ModifyFlags.DISTORTION, reverse=False)
    center = (np.array([width,height])-1)/2
    scale = min(width,height)/2

    def grid(xs, ys):
        pts = np.array([(x,y) for x in xs for y in ys])*(2*center)
        mapped = np.array([modifier.apply_geometry_distortion(float(x),float(y),1,1)[0,0]
                           for x,y in pts])
        return (pts-center)/scale, (mapped-center)/scale

    u, mapped = grid([0,.1,.3,.65,.9,1], [0,.16,.51,.82,1])
    radius = np.linalg.norm(u, axis=1)
    poly = np.polynomial.Polynomial.fit(radius,np.sum(mapped*u,axis=1)/radius**2,3).convert()
    # Lensfun maps an ideal output pixel to the distorted source pixel. Hugin
    # normalizes its radial polynomial to one at a radius of half the short
    # side. Absorb that scale into HFOV while retaining the optical mapping.
    radial = np.polynomial.Polynomial([0, 1]) * poly
    derivative = radial.deriv()
    extent = np.linalg.norm(center / scale)
    checkpoints = [0., extent] + [x.real for x in derivative.deriv().roots()
                                  if np.isreal(x) and 0 < x.real < extent]
    require(min(derivative(x) for x in checkpoints) > 0, "non-monotonic radial mapping")
    h = brentq(lambda value: value * poly(value) - 1, .7, 1.3)
    d, c, b, a = poly.coef * h ** np.arange(1, 5)
    u, mapped = grid([.01,.19,.39,.5,.71,.98], [.02,.27,.54,.78,.99])
    r = np.linalg.norm(u, axis=1) / h
    pred = u / h * (d + c*r + b*r**2 + a*r**3)[:, None]
    residual = float(np.max(np.linalg.norm(pred - mapped, axis=1)) * scale)
    require(residual < .05, "radial model fit failed")
    return dict(a=float(a), b=float(b), c=float(c),
                v=math.degrees(2 * math.atan(h * math.tan(math.radians(hfov) / 2))),
                held_out_max_px=residual)


def propose(paths, pto, attestations, *, enabled=False, user_preset=False):
    """Inspect an unmodified linked PTO and SHA-256 keyed development records.

    A record certifies the complete visible sensor area, lens mount, projection,
    and an independently verified rendering chain without distortion correction.
    Missing evidence leaves the caller on its normal solver.
    """
    if not enabled or user_preset:
        return ("disabled" if not enabled else "user preset"), None
    try:
        import lensfunpy as lf
        require(lf.__version__ == "1.17.0" and tuple(lf.lensfun_version) == (0, 3, 3, 0),
                "unsupported Lensfun runtime")
        content = pto if isinstance(pto, bytes) else Path(pto).read_bytes()
        image_lines = [line for line in content.splitlines() if line.startswith(b"i ")]
        rows = [line.split(b' n"')[0].split() for line in image_lines]
        paths = [Path(path).resolve(strict=True) for path in paths]
        require(len(rows) == len(paths) and len(rows) >= 2, "inconsistent image group")
        for path, line in zip(paths, image_lines):
            require(matches_image(line, path), "unverified PTO image path")
        def token(row, key):
            return next(t[len(key):] for t in row if re.fullmatch(key + rb"[=+\-\d.eE]+", t))
        for idx, row in enumerate(rows):
            require(token(row, b"f") == b"0", "unsupported PTO projection")
            for key in (b"a", b"b", b"c", b"d", b"e", b"g", b"t"):
                value = token(row, key)
                require(value == b"=0" if idx else float(value) == 0, "existing lens preset or unlinked lens")
            if idx:
                require(token(row, b"v") == b"=0", "unlinked field of view")
        infos = {photo(path, attestations) for path in paths}
        require(len(infos) == 1, "mixed lens group")
        info = infos.pop()
        focal, width, height = info[4:7]
        require(all(int(token(row, b"w")) == width and int(token(row, b"h")) == height for row in rows),
                "PTO dimensions differ")
        db, lens, crop, samples = profile(lf, info)
        crops = re.findall(rb"(?m)^#-hugin\s+cropFactor=([0-9.]+)", content)
        require(len(crops) == len(rows) and all(abs(float(value)-crop) < .001 for value in crops),
                "PTO crop factor differs or is unknown")
        require(all(not any(t.startswith(b"S") for t in row) for row in rows), "cropped PTO")
        mapping = convert(lf, lens, crop, focal, width, height, float(token(rows[0], b"v")))
        mapping.update(lens=lens.model, measured_focals=samples, focal=focal)
        return "eligible", mapping
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError, ArithmeticError,
            StopIteration, ET.ParseError, AttributeError, IndexError) as exc:
        return "stock: " + str(exc), None


def apply_seed(content_bytes, mapping):
    def replace_row(match):
        row, separator, filename = match[0].partition(b' n"')
        for key in ("a", "b", "c", "v"):
            param = rb"(?<= )" + key.encode() + rb"[-+.\deE]+(?= |$)"
            value = (key + format(mapping[key], ".15g")).encode()
            row, count = re.subn(param, value, row, count=1)
            require(count == 1, "missing anchor parameter " + key)
        return row + separator + filename

    content, count = re.subn(rb"(?m)^i [^\r\n]+", replace_row, content_bytes, count=1)
    require(count == 1, "missing anchor image")
    return content
