"""Prepare model-controlled starts paired with official door validation videos."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import h5py
import numpy as np

from run_original_door_eval import PROJECT, classify, write_json


def video_references(trajectory, h5_path):
    videos = {}
    for name, dataset in trajectory['obs/sensor_data'].items():
        if not isinstance(dataset, h5py.Dataset):
            continue
        if dataset.dtype.kind == 'u' and dataset.ndim == 1:
            value = dataset[()].tobytes().decode().rstrip('\0')
            if value.endswith('.mp4'):
                path = (h5_path.parent / value).resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
                videos[name] = str(path)
    if not all(k in videos for k in ['head_camera', 'wrist_camera_l', 'wrist_camera_r']):
        raise ValueError(f'Missing reference RGB videos: {h5_path}')
    return videos


def prepare(source, target, scene_split, previous):
    if target.exists():
        raise FileExistsError(target)
    os.environ.setdefault('MLSPACES_ASSETS_DIR', str(PROJECT / 'molmospaces/assets'))
    path = PROJECT / 'molmospaces/scripts/benchmarks/create_json_benchmark.py'
    spec = importlib.util.spec_from_file_location('official_benchmark_converter', path)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    # This public release predates the experiment-config class rename.
    # Keep the compatibility mapping local; do not modify either upstream fork.
    base_unpickler = converter.ConfigUnpickler

    class LegacyDoorConfigUnpickler(base_unpickler):
        def find_class(self, module, name):
            if module in ['mujoco_thor.configs.abstract_exp_config',
                          'molmo_spaces.configs.abstract_exp_config'] and name == 'MjThorExpConfig.SavedEpisode':
                from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
                return MlSpacesExpConfig.SavedEpisode
            return super().find_class(module, name)

    converter.ConfigUnpickler = LegacyDoorConfigUnpickler
    from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec

    episodes, references = [], []
    for h5_path in sorted(source.glob('house_*/*.h5')):
        with h5py.File(h5_path, 'r') as data:
            keys = sorted(k for k in data if k.startswith('traj_'))
            valid = np.asarray(data['valid_traj_mask'], dtype=bool)
            if len(valid) != len(keys) or not valid.all():
                raise ValueError(f'Review invalid source trajectories: {h5_path}')
            for key in keys:
                trajectory = data[key]
                scene = json.loads(trajectory['obs_scene'][()])
                frozen = converter.extract_frozen_config(scene)
                episode = converter.frozen_config_to_episode_spec(
                    frozen, scene, int(h5_path.parent.name.split('_')[1]),
                    'procthor-10k', scene_split, str(h5_path.resolve()), key,
                    len(trajectory['success']), (1024, 576), 'RBY1GoProD455CameraSystem',
                ).model_dump()
                config = frozen.task_config
                for field in ['door_body_name', 'articulated_joint_range',
                              'articulated_joint_reset_state', 'door_openness_threshold']:
                    value = getattr(config, field)
                    episode['task'][field] = value.tolist() if hasattr(value, 'tolist') else value
                episode['task']['task_cls'] = 'molmo_spaces.tasks.opening_tasks.DoorOpeningTask'
                episode['seed'] = 42
                EpisodeSpec(**episode)
                index = len(episodes)
                references.append({'index': index, 'source_h5': str(h5_path.resolve()),
                    'source_h5_sha256': hashlib.sha256(h5_path.read_bytes()).hexdigest(),
                    'source_traj_key': key, 'house': episode['house_index'],
                    'source_videos': video_references(trajectory, h5_path),
                    'expert_metrics': classify(h5_path, trajectory_key=key)})
                episodes.append(episode)
    if not episodes:
        raise ValueError('No source trajectories found')
    previous_episodes = json.loads(previous.read_text())
    old_scenes = {(e['scene_dataset'], e['data_split'], e['house_index']) for e in previous_episodes}
    new_scenes = {(e['scene_dataset'], e['data_split'], e['house_index']) for e in episodes}
    target.mkdir(parents=True)
    write_json(target / 'benchmark.json', episodes)
    write_json(target / 'references.json', references)
    write_json(target / 'selection.json', {
        'source_dataset': str(source.resolve()), 'source_partition': 'published validation',
        'scene_split': scene_split, 'count': len(episodes), 'seed': 42,
        'upstream_indices': list(range(len(episodes))),
        'checkpoint': str(PROJECT.parent / 'hf_models/MolmoBot-RBY1Multitask'),
        'eval_config': 'olmo.eval.configure_molmo_spaces:MolmoBotRBY1DoorPlusOpenEvalConfig',
        'horizon': 1000, 'terminate_upon_success': False, 'min_grasp_frames': 30,
        'inputs': {'point_prompts': True, 'conditioning_image': True, 'head_camera_warp': True},
        'references': str((target / 'references.json').resolve()),
        'directions': dict(Counter(e['language']['task_description'] for e in episodes)),
        'previous_benchmark': str(previous.resolve()),
        'previous_scene_overlap': len(old_scenes & new_scenes),
        'initialization': 'SavedEpisode scene and robot configuration converted with upstream converter; not full physics-state replay.'})
    print(json.dumps({'count': len(episodes), 'houses': len(new_scenes),
                      'previous_scene_overlap': len(old_scenes & new_scenes)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--scene-split', choices=['train', 'val'], required=True)
    parser.add_argument('--previous', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.benchmark.resolve(), args.scene_split, args.previous)
