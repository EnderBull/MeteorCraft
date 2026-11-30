"""Capture-pattern inference must be bounded and reject contradicted/irregular input."""
import numpy as np
from scipy.spatial.transform import Rotation
from meteor_align.sequence_seed import hypotheses,RATE

def record(i,step=23.):
    matrix=Rotation.from_rotvec(np.deg2rad([0,step*i,0])).as_matrix()
    matrix=matrix@Rotation.from_rotvec([0,0,-RATE*20*i]).as_matrix()
    return {'payload':{'frame_pose':{'icrs_to_camera':matrix.tolist()}}}

def test_sequence_guards():
    items=[{'id':str(i)} for i in range(20)]
    meta={i:{'time_seconds':10000+20*i} for i in range(20)}
    known={i:record(i) for i in [4,5,6]}
    guesses=hypotheses(items,known,meta,2)
    assert len(guesses)==1
    assert np.allclose(guesses[0][2],record(2)['payload']['frame_pose']['icrs_to_camera'])
    assert not hypotheses(items,{4:known[4],5:known[5]},meta,2)
    assert not hypotheses(items,known,meta,19)
    bad=dict(known);bad[6]=record(6,30)
    assert not hypotheses(items,bad,meta,2)
    bad=dict(known);bad[3]=record(3,30)
    assert not hypotheses(items,bad,meta,2)
    missing={**meta,2:{'time_seconds':None}}
    assert not hypotheses(items,known,missing,2)
    backwards={**meta,5:{'time_seconds':meta[4]['time_seconds']-1}}
    assert not hypotheses(items,known,backwards,2)

if __name__=='__main__':
    test_sequence_guards()
    print('sequence guards passed')
