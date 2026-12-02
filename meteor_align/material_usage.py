"""Independent base/meteor participation; legacy roles require explicit confirmation."""
import copy
def belongs(item, purpose):
    usage = item.get('usage')
    return usage == purpose or (usage == 'both' and purpose in ('base', 'meteor'))
def enabled(item,purpose):return belongs(item,purpose) and item.get(purpose+'_enabled',item.get('enabled',True))
def snapshot(project,purpose,selected_only=False):
    p=copy.deepcopy(project)
    p['sources']=[i for i in p['sources'] if belongs(i,purpose)]
    for i in p['sources']:i['enabled']=enabled(i,purpose)
    if selected_only:p['sources']=[i for i in p['sources'] if i['enabled'] and i.get('polygons')]
    return p
def merge(original,updated):
    result=copy.deepcopy(original);by_id={i['id']:i for i in updated['sources']}
    for i,item in enumerate(result['sources']):
        if item['id'] in by_id:
            new=by_id[item['id']];new['enabled']=item.get('enabled',True);result['sources'][i]=new
    for key,value in updated.items():
        if key not in ('sources','reference','reference_astrometry','local_projection'):result[key]=value
    return result


def remove_from_purpose(project, ids, purpose):
    """Remove only the active use; preserve shared source geometry and other use."""
    from .materials import remove_sources
    other='meteor' if purpose=='base' else 'base'
    drop=[]
    for item in project['sources']:
        if item['id'] not in ids:continue
        if belongs(item,other):
            item['usage']=other;item[purpose+'_enabled']=False
        else:drop.append(item['id'])
    remove_sources(project,drop)
