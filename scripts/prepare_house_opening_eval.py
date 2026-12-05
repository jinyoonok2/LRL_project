"""Prepare atomic door evaluation from recorded house-validation phase starts."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import re

import h5py
import numpy as np

from run_original_door_eval import PROJECT, write_json
from lrl_molmospaces_extensions.recovery.source import json_row


def opening_start(trajectory, scene):
    phases = np.asarray(trajectory['obs/extra/policy_phase']).reshape(-1)
    ids = [value for name, value in scene['policy_phases'].items()
           if name == 'door_opening' or name.startswith('door_opening:')]
    frames = np.flatnonzero(np.isin(phases, ids))
    if not len(frames):
        raise ValueError('Missing recorded opening phase')
    frame = int(frames[0])
    if json_row(trajectory['obs/extra/task_info'], frame).get('handle_grasped'):
        raise ValueError('Opening-phase start already grasps the handle')
    return frame


def head_video_reference(trajectory, path):
    raw = trajectory['obs/sensor_data/head_camera'][()]
    if isinstance(raw, np.ndarray):
        raw = raw.tobytes()
    name = raw.decode().rstrip('\0') if isinstance(raw, bytes) else str(raw)
    video = (path.parent / name).resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    return {'head_camera': str(video)}


def prepare(target):
    if target.exists():
        raise FileExistsError(target)
    os.environ.setdefault('MLSPACES_ASSETS_DIR', str(PROJECT / 'molmospaces/assets'))
    os.environ.setdefault('MLSPACES_CACHE_DIR', '/bigtemp/xna8aw/LRL/cache/molmo-spaces-resources')
    module_path = PROJECT / 'molmospaces/scripts/benchmarks/create_json_benchmark.py'
    spec = importlib.util.spec_from_file_location('house_opening_converter', module_path)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec

    root = PROJECT / 'results/final/house'
    train = {p.resolve() for p in (root / 'train').glob('house_*/*.h5')}
    manifest = json.loads((root / 'split_manifest.json').read_text())
    if set(manifest['houses']['train']) & set(manifest['houses']['val']):
        raise ValueError('House split overlaps')
    episodes, references, excluded = [], [], []
    for path in sorted((root / 'val').glob('house_*/*.h5')):
        if path.resolve() in train:
            raise ValueError(f'Training source in validation: {path}')
        with h5py.File(path, 'r') as source:
            keys = sorted(k for k in source if k.startswith('traj_'))
            valid = np.asarray(source['valid_traj_mask'], dtype=bool)
            if len(keys) != len(valid) or not valid.all():
                raise ValueError(f'Invalid trajectory mask: {path}')
            for key in keys:
                trajectory = source[key]
                scene = json_row(trajectory['obs_scene'], ())
                frame = opening_start(trajectory, scene)
                if bool(trajectory['success'][frame]):
                    excluded.append({'source_h5': str(path.resolve()), 'source_traj_key': key,
                        'source_frame': frame, 'reason': 'Already successful at the recorded opening-phase start'})
                    continue
                frozen = converter.extract_frozen_config(scene)
                episode = converter.frozen_config_to_episode_spec(
                    frozen, scene, int(path.parent.name.split('_')[1]),
                    'procthor-10k', 'train', str(path.resolve()), key,
                    len(trajectory['success']), (1024, 576),
                    'RBY1GoProD455CameraSystem').model_dump()
                config = frozen['task_config'] if isinstance(frozen, dict) else frozen.task_config
                for field in ('door_body_name', 'articulated_joint_range',
                              'articulated_joint_reset_state', 'door_openness_threshold'):
                    value = config[field] if isinstance(config, dict) else getattr(config, field)
                    episode['task'][field] = value.tolist() if hasattr(value, 'tolist') else value
                qpos = json_row(trajectory['obs/agent/qpos'], frame)
                if not qpos or not all(np.isfinite(v).all() for v in qpos.values()):
                    raise ValueError('Invalid recorded joint positions')
                base = np.asarray(trajectory['obs/extra/robot_base_pose'][frame]).tolist()
                angle = float(np.asarray(json_row(trajectory['obs/extra/door_state'], frame)['joint_angle']).reshape(-1)[0])
                episode['robot']['init_qpos'] = qpos
                episode['task'].update(
                    task_cls='molmo_spaces.tasks.opening_tasks.DoorOpeningTask',
                    task_type='door_opening', robot_base_pose=base,
                    articulated_joint_reset_state=[angle])
                directions = re.findall(r'\b(push|pull)\b', scene['task_description'].lower())
                if len(directions) != 1:
                    raise ValueError('Ambiguous opening direction')
                episode['language']['task_description'] = f'{directions[0].capitalize()} the door open'
                episode['seed'] = 42
                EpisodeSpec(**episode)
                references.append({'index': len(episodes), 'source_h5': str(path.resolve()),
                    'source_traj_key': key, 'source_frame': frame,
                    'source_time_seconds': frame * scene['policy_dt_ms'] / 1000,
                    'house': episode['house_index'], 'source_videos': head_video_reference(trajectory, path),
                    'initial_state': {'qpos': qpos, 'base_pose': base, 'door_angle': angle}})
                episodes.append(episode)
        if len(episodes) % 20 == 0:
            print(f'Prepared {len(episodes)} opening starts', flush=True)
    if len(episodes) + len(excluded) != manifest['counts']['val'] or manifest['counts']['val'] != 169:
        raise ValueError(f'Expected 169 inspected starts, found {len(episodes) + len(excluded)}')
    write_json(target / 'benchmark.json', episodes)
    write_json(target / 'references.json', references)
    write_json(target / 'excluded.json', excluded)
    write_json(target / 'selection.json', {
        'count': len(episodes), 'seed': 42, 'upstream_indices': list(range(len(episodes))),
        'source_dataset': str(root / 'val'), 'source_partition': 'house validation',
        'source_trajectory_count': 169, 'excluded_already_successful': len(excluded),
        'houses': len({e['house_index'] for e in episodes}), 'scene_split': 'train',
        'checkpoint': str(PROJECT.parent / 'hf_models/MolmoBot-RBY1Multitask'),
        'eval_config': 'olmo.eval.configure_molmo_spaces:MolmoBotRBY1DoorPlusOpenEvalConfig',
        'horizon': 1000, 'terminate_upon_success': False, 'min_grasp_frames': 30,
        'inputs': {'point_prompts': True, 'conditioning_image': True, 'head_camera_warp': True},
        'references': str((target / 'references.json').resolve()),
        'expert_reference_views': ['head_camera'],
        'verify_reference_initial_state': True,
        'grasp_signal': 'target_handle',
        'directions': dict(Counter(e['language']['task_description'] for e in episodes)),
        'initialization': 'First recorded door_opening phase: robot joint positions, world base pose, target-door angle; source scene configuration. Velocities and simulator integration state reset, not exact physics replay.',
        'scope': 'Atomic door opening after expert navigation; does not evaluate navigation or fine-tuning improvement.'})
    print(f'Prepared {len(episodes)} starts across 12 houses: {target}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    prepare(parser.parse_args().benchmark.resolve())
