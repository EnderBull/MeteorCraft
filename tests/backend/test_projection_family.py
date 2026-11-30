"""Sky-coordinate round trips, chart layouts and project serialization."""
import numpy as np
from meteor_align.projection_family import CLASSES
from meteor_align.panorama_target import canvas_from_payload
from meteor_align.catalog_solver import vectors
rng=np.random.default_rng(25)
for name,cls in CLASSES.items():
    canvas=cls([110,25],[-1,-1],.01,[400,300],17,True)
    if name=='cubemap':
        canvas=cls([110,25],[.005,.005],.01,[600,400],17,True)
        points=rng.uniform([0,0],[599,399],(2000,2))
    else:points=rng.uniform([50,50],[150,150],(2000,2))
    sky=canvas.pixel_to_sky_points(points);valid=np.isfinite(sky).all(1)
    back=canvas.sky_to_pixel_points(sky[valid]);assert np.max(abs(back-points[valid]))<1e-8,name
    restored=canvas_from_payload(canvas.payload())
    assert np.allclose(vectors(restored.pixel_to_sky_points(points[valid])),vectors(sky[valid]),atol=1e-12),name
    print(name,'round-trip passed')
