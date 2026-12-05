"""Compare complete old/new recipe rollouts on the same episode indices."""
import argparse
import json
from pathlib import Path

from run_original_door_eval import write_json


def read_rows(folder, expected):
    rows = [json.loads(p.read_text()) for p in folder.glob('shard_*/episode_*.json')]
    ids = [r['index'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(range(expected)):
        raise ValueError(f'Incomplete/duplicate episode indices: {folder}: {len(ids)}/{expected}')
    if any(r['status'] != 'completed' for r in rows):
        raise ValueError(f'Execution errors remain in {folder}')
    return {r['index']: r for r in rows}


def metrics(rows):
    n = len(rows)
    opened = sum(r['opening_success'] for r in rows.values())
    grasp = sum(r['opening_success'] and (r.get('grasp_frames_through_first_success') or 0) >= 30 for r in rows.values())
    full = sum(r['grasp_qualified_success'] for r in rows.values())
    return {'episodes': n, 'opened': opened, 'opening_rate': opened/n,
        'grasp_by_first_success': grasp, 'grasp_by_first_success_rate': grasp/n,
        'grasp_full_rollout': full, 'grasp_full_rollout_rate': full/n}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', type=Path, required=True)
    args = p.parse_args()
    protocol = json.loads((args.record/'protocol.json').read_text())
    old = read_rows(Path(protocol['old_output']), protocol['episodes'])
    new = read_rows(Path(protocol['new_output']), protocol['episodes'])
    if any(old[i]['source'] != new[i]['source'] or old[i]['house'] != new[i]['house'] for i in old):
        raise ValueError('Old/new episode identities differ')
    report = {'complete': True, 'scope': protocol['comparison'],
        'old_20k': metrics(old), 'corrected_20k': metrics(new),
        'paired_opening': {'both': sum(old[i]['opening_success'] and new[i]['opening_success'] for i in old),
            'old_only': sum(old[i]['opening_success'] and not new[i]['opening_success'] for i in old),
            'new_only': sum(new[i]['opening_success'] and not old[i]['opening_success'] for i in old),
            'neither': sum(not old[i]['opening_success'] and not new[i]['opening_success'] for i in old)},
        'limitation': 'Single training seed; several recipe changes. Does not isolate point conditioning or establish physical grasp closure.'}
    report['opening_change_percentage_points'] = 100*(report['corrected_20k']['opening_rate']-report['old_20k']['opening_rate'])
    write_json(args.record/'comparison.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
