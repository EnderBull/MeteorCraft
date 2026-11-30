"""Read-only audit of held-out terrain correspondences and connected components.

The check points were screened during pair matching; these are not blind tests.
This script does not fit poses, alter images or declare visual acceptance.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(folder, requested_project=None):
    from meteor_align.ground_camera import rays

    graph = json.loads((folder / 'ground-graph.json').read_text(encoding='utf-8'))
    report = json.loads((folder / 'plan/report.json').read_text(encoding='utf-8'))
    project = json.loads((folder / 'plan/project.json').read_text(encoding='utf-8'))
    ground = report['ground']
    requested = json.loads(requested_project.read_text(encoding='utf-8-sig')) if requested_project else project
    roles = {s['id']: s['content_role']
             for s in requested['sources'] if s.get('enabled', True) and s.get('base_enabled', True)}
    nodes = {key for key, role in roles.items() if role in ('mixed', 'ground')}
    neighbours = {key: set() for key in nodes}
    checks = []
    for edge in graph['edges']:
        a, b = edge['source_id'], edge['target_id']
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
        if a not in ground['poses'] or b not in ground['poses']:
            checks.append({'source': a, 'target': b, 'status': 'missing_pose'})
            continue
        va = rays(edge['check_a'], ground, a) @ np.asarray(ground['poses'][a])
        vb = rays(edge['check_b'], ground, b) @ np.asarray(ground['poses'][b])
        va /= np.linalg.norm(va, axis=1)[:, None]
        vb /= np.linalg.norm(vb, axis=1)[:, None]
        error = np.degrees(np.arccos(np.clip(np.sum(va * vb, axis=1), -1, 1)))
        checks.append({'source': a, 'target': b, 'count': len(error),
                       'median_deg': float(np.median(error)),
                       'p95_deg': float(np.percentile(error, 95)),
                       'max_deg': float(error.max()),
                       'pair_validation': edge.get('validation')})
    components = []
    unseen = set(neighbours)
    while unseen:
        reached, pending = set(), [min(unseen)]
        while pending:
            key = pending.pop()
            if key in reached:
                continue
            reached.add(key)
            pending.extend(neighbours[key] - reached)
        unseen -= reached
        components.append({'ids': sorted(reached),
                           'mixed_anchors': sorted(key for key in reached if roles.get(key) == 'mixed'),
                           'contains_reference': ground['anchor_id'] in reached,
                           'edges': sum(len(neighbours[key]) for key in reached) // 2})
    return {'scope': 'screened held-out correspondences; no fit or visual acceptance',
            'requested_source_count': len(roles), 'prepared_source_count': len(project['sources']),
            'request_scope_verified': requested_project is not None,
            'omitted_from_plan': sorted(set(roles) - {s['id'] for s in project['sources']}),
            'anchor_id': ground['anchor_id'],
            'components': components, 'checks': checks,
            'missing_ground': sorted(key for key in nodes if roles[key] == 'ground' and key not in ground['poses']),
            'prior_only_mixed': sorted(key for key in nodes if roles[key] == 'mixed' and not neighbours[key]),
            'over_0_18_deg': sum(row.get('p95_deg', 0) > .18 for row in checks)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--requested-project', type=Path, help='Original task input, including omitted sources')
    args = parser.parse_args()
    result = audit(args.folder, args.requested_project)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in result.items() if key not in ('checks', 'components')}, ensure_ascii=False))
