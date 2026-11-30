"""诊断帧间空间色差；不生成可直接应用于整幅全景的校正模型。"""
import numpy as np


def diagnose_pairs(samples,masks,positions):
    positions=np.asarray(positions)
    # 固定棋盘区块划分，避免逐点交错把紧邻采样全部当作独立证据。
    cells=np.floor(positions*16).astype(int)
    training=(cells.sum(axis=1)%2)==0
    design=np.column_stack((np.ones(len(positions)),positions*2-1))
    reports=[]
    for i in range(len(samples)):
        for j in range(i+1,len(samples)):
            overlap=masks[i]&masks[j]
            ids=np.flatnonzero(overlap);train=np.flatnonzero(overlap&training);check=np.flatnonzero(overlap&~training)
            if len(ids)<80:continue
            row=dict(source=i,target=j,train_samples=len(train),check_samples=len(check))
            if min(len(train),len(check))<40 or min(len(np.unique(cells[train],axis=0)),len(np.unique(cells[check],axis=0)))<3:
                row.update(status='insufficient_spatial_support');reports.append(row);continue
            a=design[train];delta=samples[i]-samples[j]
            if np.linalg.matrix_rank(a)<3 or np.linalg.cond(a)>100:
                row.update(status='ill_conditioned');reports.append(row);continue
            constant=np.median(delta[train],axis=0)
            coefficients=np.linalg.lstsq(a,delta[train],rcond=None)[0]
            # 固定四轮稳健拟合，仅使用训练区；不根据检查区重试或改参数。
            for _ in range(4):
                residual=delta[train]-a@coefficients
                scale=np.maximum(1.,1.4826*np.median(abs(residual-np.median(residual,axis=0)),axis=0))
                for c in range(3):
                    weights=np.minimum(1.,1.5*scale[c]/np.maximum(abs(residual[:,c]),1.))
                    root=np.sqrt(weights)
                    coefficients[:,c]=np.linalg.lstsq(a*root[:,None],delta[train,c]*root,rcond=None)[0]
            predicted=design[ids]@coefficients
            row.update(plane_coefficients_rgb=coefficients.tolist(),constant_rgb=constant.tolist(),
                max_predicted_difference=float(np.max(abs(predicted))))
            # 限制只在已观测重叠区域成立，不用于推断照片边角可安全外推。
            before=np.median(abs(delta[check]-constant),axis=0)
            after=np.median(abs(delta[check]-design[check]@coefficients),axis=0)
            row.update(check_constant_median_abs_rgb=before.tolist(),check_plane_median_abs_rgb=after.tolist(),
                check_constant_median_abs=float(np.median(abs(delta[check]-constant))),
                check_plane_median_abs=float(np.median(abs(delta[check]-design[check]@coefficients))))
            if row['max_predicted_difference']>4096:status='difference_exceeds_conservative_limit'
            elif np.any(after>before+64):status='heldout_worse'
            elif row['check_plane_median_abs']>=.95*row['check_constant_median_abs']:status='no_material_improvement'
            else:status='promising_pair_only'
            row['status']=status;reports.append(row)
    return dict(pairs=reports,split='16x16 fixed measurement-canvas checkerboard blocks; four training-only IRLS iterations',
        scope='pairwise diagnostic only; no global correction, no extrapolation acceptance, not physical sky subtraction')
