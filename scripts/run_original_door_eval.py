"""Evaluate the released multitask checkpoint and classify recorded grasp."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import h5py
import numpy as np

from lrl_molmospaces_extensions.recovery.source import grasp_mask, json_row

PROJECT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def select_indices(episodes, count=100, seed=42):
    if count < 2 or count % 2:
        raise ValueError('Use a positive even count for equal push/pull sampling')
    groups = {'push': [], 'pull': []}
    for i, episode in enumerate(episodes):
        text = episode.get('language', {}).get('task_description', '').lower()
        for direction in groups:
            if re.search(r'\b' + direction + r'\b', text):
                groups[direction].append(i)
                break
    rng = np.random.default_rng(seed)
    chosen = []
    for direction, indices in groups.items():
        if len(indices) < count // 2:
            raise ValueError(f'Not enough {direction} episodes')
        chosen.extend(int(i) for i in rng.choice(indices, count // 2, replace=False))
    rng.shuffle(chosen)
    return chosen


def prepare(source, target, count, seed):
    if target.exists():
        raise FileExistsError(f'Choose a new preparation directory: {target}')
    raw = source.read_bytes()
    episodes = json.loads(raw)
    indices = select_indices(episodes, count, seed)
    chosen = []
    for i in indices:
        episode = episodes[i]
        if episode['task']['task_cls'].split('.')[-1] != 'DoorOpeningTask':
            raise ValueError('Expected an atomic DoorOpeningTask benchmark')
        episode['seed'] = seed
        chosen.append(episode)
    target.mkdir(parents=True)
    write_json(target / 'benchmark.json', chosen)
    write_json(target / 'selection.json', {'source_benchmark': str(source.resolve()),
        'source_sha256': hashlib.sha256(raw).hexdigest(), 'source_episode_count': len(episodes),
        'count': count, 'seed': seed, 'upstream_indices': indices,
        'checkpoint': str(PROJECT.parent / 'hf_models/MolmoBot-RBY1Multitask'),
        'eval_config': 'olmo.eval.configure_molmo_spaces:MolmoBotRBY1DoorPlusOpenEvalConfig',
        'horizon': 1000, 'terminate_upon_success': False, 'min_grasp_frames': 30,
        'inputs': {'point_prompts': True, 'conditioning_image': True, 'head_camera_warp': True}})
    print(json.dumps({'episodes': count, 'push': count // 2, 'pull': count // 2,
                      'benchmark': str(target)}))


def classify(h5_path, minimum=30, trajectory_key='traj_0', handle_only=False):
    with h5py.File(h5_path) as data:
        trajectory = data[trajectory_key]
        signals = [key for key in ['obs/extra/rby1_left_grasp_state',
            'obs/extra/rby1_right_grasp_state', 'obs/extra/task_info'] if key in trajectory]
        if not signals:
            raise ValueError('No recorded grasp signals; classification unavailable')
        success = np.asarray(trajectory['success'], dtype=bool)
        grasp = grasp_mask(trajectory)
        if handle_only:
            info = trajectory['obs/extra/task_info'][:]
            decoded = [json_row(info, i) for i in range(len(info))]
            if any('handle_grasped' not in row for row in decoded):
                raise ValueError('Target-handle contact signal is missing')
            grasp = np.asarray([bool(row['handle_grasped']) for row in decoded])
        opening = bool(success.any())
        count = int(grasp.sum())
        padded = np.r_[False, grasp, False].astype(int)
        starts = np.flatnonzero(np.diff(padded) == 1)
        ends = np.flatnonzero(np.diff(padded) == -1)
        longest = int((ends - starts).max()) if len(starts) else 0
        first_success = int(np.flatnonzero(success)[0]) if opening else None
        return {'opening_success': opening, 'grasp_frames': count,
            'grasp_qualified_success': opening and count >= minimum,
            'longest_consecutive_grasp_frames': longest, 'frames': len(success),
            'first_success_frame': first_success,
            'grasp_frames_through_first_success': int(grasp[:first_success + 1].sum()) if opening else None,
            'grasp_frames_after_first_success': int(grasp[first_success + 1:].sum()) if opening else None,
            'label': 'opened_with_grasp' if opening and count >= minimum else
                     'opened_without_qualifying_grasp' if opening else 'did_not_open'}


def verify_initial_state(h5_path, reference):
    """Reject resets that silently use the navigation start or a different door."""
    expected = reference['initial_state']
    with h5py.File(h5_path, 'r') as data:
        trajectory = data['traj_0']
        actual = json_row(trajectory['obs/agent/qpos'], 0)
        if set(actual) != set(expected['qpos']):
            raise ValueError('Initial robot move groups differ from the opening reference')
        for name, values in expected['qpos'].items():
            if not np.allclose(actual[name], values, atol=2e-4, rtol=0):
                raise ValueError(f'Initial joint positions differ from opening reference: {name}')
        base = np.asarray(trajectory['obs/extra/robot_base_pose'][0])
        target = np.asarray(expected['base_pose'])
        if not np.allclose(base[:3], target[:3], atol=2e-3, rtol=0) or not np.isclose(
                abs(np.dot(base[3:], target[3:])), 1, atol=2e-3):
            raise ValueError('Initial world base pose differs from opening reference')
        angle = np.asarray(json_row(trajectory['obs/extra/door_state'], 0)['joint_angle']).reshape(-1)[0]
        if not np.isclose(angle, expected['door_angle'], atol=2e-4, rtol=0):
            raise ValueError('Initial door angle differs from opening reference')
        if bool(trajectory['success'][0]):
            raise ValueError('Evaluation starts with the door already successful')
    return 'recorded joint positions, world base pose and target-door angle verified'


def episode_command(selection, benchmark, episode_root, index):
    horizon = selection.get('episode_horizons', {}).get(str(index), selection['horizon'])
    command = [sys.executable, '-u', 'launch_scripts/run_eval.py',
        '--checkpoint_path', selection['checkpoint'], '--benchmark_path', str(benchmark),
        '--eval_config_cls', selection['eval_config'], '--output_dir', str(episode_root),
        '--idx', str(index), '--num_workers', '1', '--task_horizon', str(horizon)]
    if selection.get('terminate_upon_success', False):
        command.append('--terminate_upon_success')
    return command


def action_environment(selection):
    return dict(os.environ, RBY1_MODEL_ACTION_SEED=str(selection.get('action_sampling_seed', selection.get('seed', 42))))


def evaluate(benchmark, output, shard, shard_size):
    selection = json.loads((benchmark / 'selection.json').read_text())
    if selection.get('requires_validity_review') and not selection.get('validity_review'):
        raise ValueError('Finalize the shared simulator validity mask before policy rollouts')
    episodes = json.loads((benchmark / 'benchmark.json').read_text())
    references = {r['index']: r for r in json.loads(Path(selection['references']).read_text())} if selection.get('references') else {}
    start = shard * shard_size
    if not 0 <= start < len(episodes):
        raise ValueError('Shard is outside the selected benchmark')
    folder = output / f'shard_{shard}'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(start, min(start + shard_size, len(episodes))):
        row_path = folder / f'episode_{index:03d}.json'
        if row_path.exists():
            row = json.loads(row_path.read_text())
            rows.append(row)
            continue
        episode_root = folder / f'episode_{index:03d}'
        if episode_root.exists():
            raise ValueError(f'Incomplete episode requires review before retry: {episode_root}')
        log = folder / f'episode_{index:03d}.log'
        command = episode_command(selection, benchmark, episode_root, index)
        print(f'Evaluating {selection.get("model_label", "original model")}: episode {index}, upstream {selection["upstream_indices"][index]}', flush=True)
        with log.open('w') as stream:
            env = action_environment(selection)
            result = subprocess.run(command, cwd=PROJECT / 'MolmoBot/MolmoBot', stdout=stream, stderr=subprocess.STDOUT, env=env)
        outcomes = re.findall(r'^house_[^\n]+/ep\d+: (pass|fail)$', log.read_text(), re.MULTILINE)
        row = {'index': index, 'upstream_index': selection['upstream_indices'][index],
            'house': episodes[index]['house_index'], 'source': episodes[index].get('source'),
            'process_exit': result.returncode, 'benchmark_reported_success': outcomes[-1] == 'pass' if outcomes else None,
            'status': 'error', 'opening_success': None, 'grasp_qualified_success': None}
        row['action_sampling_seed'] = selection.get('action_sampling_seed', selection.get('seed', 42))
        if index in references:
            row['expert_reference'] = references[index]
        try:
            paths = list(episode_root.rglob('trajectories*.h5'))
            if result.returncode != 0 or len(paths) != 1 or not outcomes:
                raise ValueError(f'Incomplete evaluation: exit={result.returncode}, H5 count={len(paths)}, outcomes={outcomes}')
            if selection.get('verify_reference_initial_state'):
                row['initial_state_verification'] = verify_initial_state(paths[0], references[index])
            row.update(classify(paths[0], selection['min_grasp_frames'],
                handle_only=selection.get('grasp_signal') == 'target_handle'),
                status='completed', model_h5=str(paths[0]))
            row['videos'] = [str(p) for p in sorted(paths[0].parent.rglob('*.mp4'))]
            view = output / 'classified' / row['label'] / f'episode_{index:03d}_house_{row["house"]}'
            view.mkdir(parents=True, exist_ok=True)
            for path in [paths[0], *map(Path, row['videos'])]:
                destination = view / path.name
                if not destination.is_symlink():
                    destination.symlink_to(path.resolve())
            write_json(view / 'metrics.json', row)
        except (OSError, ValueError, KeyError) as exc:
            row.update(status='error', error=f'{type(exc).__name__}: {exc}')
        write_json(row_path, row)
        rows.append(row)
        write_json(folder / 'results.json', rows)
        print(json.dumps(row), flush=True)
        if row['status'] != 'completed':
            raise SystemExit('Evaluation failed; inspect this episode before continuing')
    if any(r['status'] != 'completed' for r in rows):
        raise SystemExit('Some evaluations failed; inspect per-episode logs')


def summarize(benchmark, output):
    selection = json.loads((benchmark / 'selection.json').read_text())
    rows = [json.loads(p.read_text()) for p in sorted(output.glob('shard_*/episode_*.json'))]
    ids = [r['index'] for r in rows]
    if len(ids) != len(set(ids)) or any(i not in range(selection['count']) for i in ids):
        raise ValueError('Duplicate or out-of-range episode results')
    completed = [r for r in rows if r['status'] == 'completed']
    opened = sum(r['opening_success'] for r in completed)
    grasp = sum(r['grasp_qualified_success'] for r in completed)
    summary = {'expected': selection['count'], 'recorded': len(rows), 'completed': len(completed),
        'process_or_classification_errors': len(rows) - len(completed),
        'missing': selection['count'] - len(rows), 'opened_with_grasp': grasp,
        'opened_without_qualifying_grasp': opened - grasp, 'did_not_open': len(completed) - opened,
        'opening_rate_among_completed': opened / len(completed) if completed else None,
        'grasp_qualified_rate_among_completed': grasp / len(completed) if completed else None,
        'complete': len(completed) == selection['count'], 'protocol': selection,
        'criterion': 'At least 30 cumulative recorded grasp frames and any recorded opening success; not a contact-accuracy certificate.',
        'rows': rows}
    write_json(output / 'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in {'rows','protocol'}}, indent=2))


def summarize_locked(benchmark, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summarize(benchmark, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--source', type=Path, required=True)
    prep.add_argument('--benchmark', type=Path, required=True)
    prep.add_argument('--count', type=int, default=100)
    prep.add_argument('--seed', type=int, default=42)
    for name in ['run', 'summarize']:
        p = sub.add_parser(name)
        p.add_argument('--benchmark', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        if name == 'run':
            p.add_argument('--shard', type=int, required=True)
            p.add_argument('--shard-size', type=int, default=10)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.source, args.benchmark, args.count, args.seed)
    elif args.command == 'run':
        if args.shard_size < 1:
            parser.error('Shard size must be positive')
        try:
            evaluate(args.benchmark.resolve(), args.output.resolve(), args.shard, args.shard_size)
        finally:
            summarize_locked(args.benchmark.resolve(), args.output.resolve())
    else:
        summarize_locked(args.benchmark.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
