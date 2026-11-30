"""Candidate recovery must never bypass held-out geometry or stellar validation."""
import copy
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from meteor_align import terrain_seed as t

def test_fallback(reject=False):
    model={'payload':{'camera_calibration_profile':{'intrinsics':{'scale_x_px':500.,'principal_point_x_px':300.,'principal_point_y_px':200.}}}}
    p={'sources':[dict(id='anchor',path='a',content_role='mixed',astrometry=model),dict(id='unknown',path='b',content_role='mixed')]}
    before=copy.deepcopy(p);saved={};seen=[]
    def feature(path,mask,**kw):return (path,kw.get('denoise',False))
    def pairs(a,b,**kw):
        if not a[1]:raise ValueError('no standard match')
        return {'check_a':np.zeros((6,2)),'check_b':np.zeros((6,2))}
    def rotation(*a):
        seen.append('rotation')
        if reject:raise ValueError('held-out rejection')
        return np.eye(3),{'p95_deg':.01}
    def ground(project,graph,output):
        assert len(graph['edges'])==1
        assert graph['edges'][0]['method']=='denoised'
        return dict(anchor_id='anchor',poses={},intrinsics=[500,300,200])
    with ExitStack() as stack:
        for name,value in dict(search_rotation=lambda *a: (_ for _ in ()).throw(ValueError('no coarse candidate')),model_current=lambda m,p:bool(m),segment_probability=lambda p:np.zeros((8,8)),image_features=feature,pair_matches=pairs,rotation_edge=rotation,solve_ground=ground,frame_metadata=lambda p:{'time_seconds':100},save_project=lambda p,d:saved.update({p.name:d})).items():
            stack.enter_context(patch.object(t,name,value))
        assert t.terrain_states(p,'unused',lambda s:None,lambda:False)=={}
    assert p==before  # Generating candidates cannot publish or mutate astrometry.
    assert seen
    assert bool(saved.get('terrain-graph.json')) != reject
    assert ('unknown' in saved['terrain-candidates.json']['unconnected']) == reject

def test_connectivity():
    assert t.connected_to({0},[dict(source=2,target=1),dict(source=1,target=0),dict(source=3,target=4)])=={0,1,2}

def test_algorithm_identity():
    from meteor_align.flow_state import identity
    project={'sources':[]}
    before=identity(project)
    with patch.object(t,'VERSION','future-terrain-version'):
        assert identity(project)!=before
    assert identity(project)==before

def test_search_guard():
    grid=np.array([(x,y) for x in range(60,550,90) for y in range(40,360,60)],float)
    pair=dict(train_a=grid,train_b=grid.copy(),check_a=grid[:8],check_b=grid[:8].copy())
    r,score=t.search_rotation(pair,[500,300,200])
    assert np.allclose(r,np.eye(3)) and score<.001
    pair['check_b']+=80
    try:t.search_rotation(pair,[500,300,200])
    except ValueError:pass
    else:raise AssertionError('unsupported candidate accepted')

if __name__=='__main__':
    test_connectivity();test_fallback();test_fallback(True);test_search_guard();test_algorithm_identity()
    print('terrain candidate guards passed')
