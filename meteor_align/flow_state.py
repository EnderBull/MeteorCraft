"""Small task identities: an unchanged exhausted task never starts over."""
import hashlib,json
from .project import signature


def identity(project):
    def input_signature(path):
        try:return signature(path)
        except OSError:return [str(path),'missing-or-unreadable']
    settings=project.get('catalog_solver_settings',{})
    keys=('focal_mm','sensor_width_mm','date','hint_regions','max_centroid_stars')
    params={k:settings.get(k) for k in keys}
    if not settings.get('hint_search_enabled'):params['hint_regions']=[]
    from .image_input import INPUT_VERSION
    from .sequence_seed import VERSION
    from .seed_match import SEED_VERSION
    from .terrain_seed import VERSION as TERRAIN_VERSION
    data=[TERRAIN_VERSION,'flow-v5',INPUT_VERSION,VERSION,SEED_VERSION,params,[(input_signature(i['path']),i.get('enabled',True),i.get('content_role'),i.get('role_confirmed_by')=='user',i.get('calibration_sky_region'),(i.get('astrometry') or {}).get('origin')) for i in project['sources']]]
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
