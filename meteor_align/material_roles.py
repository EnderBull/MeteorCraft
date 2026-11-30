"""素材内容分类，不把纯地景或未确认区域当成星空。"""
ROLES={'unclassified':'待确认','sky':'含天空','mixed':'含天空（局部地景）','ground':'纯地景'}


def processing_group(item):
    role=role_of(item)
    return 'sky_bearing' if role in ('sky','mixed') else role


def set_processing_group(project,ids,group):
    if group not in ('sky_bearing','ground','unclassified'):raise ValueError('未知处理组')
    changes=[]
    for item in project['sources']:
        if item['id'] not in ids:continue
        role=group
        if group=='sky_bearing':
            # 旧的细分类只决定是否需要区域蒙版，不再决定处理顺序。
            role=role_of(item)
            if role not in ('sky','mixed'):
                from .sky_segment import segment_summary
                summary=segment_summary(item['path'])
                if summary is None:raise ValueError('请先确认天空区域；本地分割模型不可用')
                role='mixed' if summary['ground_fraction']>.005 else 'sky'
        changes.append((item['id'],role))
    for key,role in changes:set_roles(project,[key],role)


def role_of(item):
    # 历史项目原本为星空处理，保留旧工作流；新导入明确待确认。
    role=item.get('content_role','sky')
    if role not in ROLES:raise ValueError('未知素材类型')
    return role


def set_roles(project,ids,role):
    if role not in ROLES:raise ValueError('未知素材类型')
    for item in project['sources']:
        if item['id'] in ids:
            item['content_role']=role
            item['role_confirmed_by']='user'
            if role=='sky' and item.get('classification_suggestion',{}).get('sky_edge_exclusion_suggested'):
                item['sky_edge_exclusion_required']=True


def require_sky(items):
    blocked=[i['id']+'（'+ROLES[role_of(i)]+'）' for i in items if role_of(i) not in ('sky','mixed')]
    blocked += [i['id']+'（含地景照片缺少天空区域模型）' for i in items if role_of(i)=='mixed' and not (i.get('astrometry') or {}).get('sky_region')]
    blocked += [i['id']+'（模型仅用于天空区域校准）' for i in items if role_of(i)=='sky' and (i.get('astrometry') or {}).get('sky_region') and not i.get('sky_edge_exclusion_required')]
    if blocked:raise ValueError('天空合成需要已确认含天空的素材及有效区域模型：'+ '、'.join(blocked))
