"""Prepare, preflight and train a reproducible house-split MolmoBot run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

PROJECT = Path(__file__).resolve().parents[1]
BOT = PROJECT / 'MolmoBot/MolmoBot'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    train = config['training']
    if train['global_batch'] % train['microbatch']:
        raise ValueError('Global batch must be divisible by microbatch')
    if train['stage_targets'] != sorted(set(train['stage_targets'])) or train['stage_targets'][-1] != train['max_updates']:
        raise ValueError('Stage targets must increase to the total update budget')
    if not 0 < train['preflight_updates'] < train['stage_targets'][0]:
        raise ValueError('Preflight must be shorter than the first training stage')
    if train['inputs']['point_prompts'] != train['inputs']['extra_conditioning_image']:
        raise ValueError('Native loader couples point prompts to the conditioning image')
    if train.get('input_audit'):
        required_images = 3 + int(train['inputs']['extra_conditioning_image'])
        if train['overrides'].get('model.mm_preprocessor.image.max_images', 0) < required_images:
            raise ValueError('Image limit would discard required camera/conditioning views')
    if Path(config['output']).resolve() == Path(config['source_dataset']).resolve():
        raise ValueError('Output cannot be the retained source dataset')
    return config


def link_file(target, source):
    if target.is_symlink():
        if target.resolve() != source.resolve():
            raise ValueError(f'Unexpected existing link: {target}')
    elif target.exists():
        raise FileExistsError(target)
    else:
        target.symlink_to(source.resolve())


def build_data_view(config):
    """Index an isolated linked view; never rewrite source H5s or source indexes."""
    import h5py
    import numpy as np
    source = Path(config['source_dataset'])
    target = Path(config['output']) / 'data'
    manifest = json.loads((source / 'split_manifest.json').read_text())
    if set(manifest['houses']['train']) & set(manifest['houses']['val']):
        raise ValueError('House overlap in the source manifest')
    sources, actual_houses, counts = {}, {}, {}
    for split in ('train', 'val'):
        index = {}
        paths = sorted((source / split).glob('house_*/*.h5'))
        sources[split] = {p.resolve() for p in paths}
        actual_houses[split] = {p.parent.name for p in paths}
        if actual_houses[split] != set(manifest['houses'][split]):
            raise ValueError('Source houses differ from the retained split manifest')
        for path in paths:
            house = target / split / path.parent.name
            house.mkdir(parents=True, exist_ok=True)
            link_file(house / path.name, path)
            with h5py.File(path, 'r') as data:
                keys = sorted(k for k in data if k.startswith('traj_'))
                mask = np.asarray(data['valid_traj_mask'], dtype=bool).reshape(-1)
                if len(mask) != len(keys) or not mask.all():
                    raise ValueError(f'Invalid source trajectory mask: {path}')
                entries = {}
                for key in keys:
                    trajectory = data[key]
                    entries[key] = len(trajectory['success'])
                    for camera in ('head_camera', 'wrist_camera_l', 'wrist_camera_r'):
                        name = trajectory[f'obs/sensor_data/{camera}'][()].tobytes().decode().rstrip('\0')
                        if Path(name).name != name:
                            raise ValueError(f'Expected a local video filename: {name}')
                        video = path.parent / name
                        if not video.is_file():
                            video = path.parent / 'other_cameras' / name
                        if not video.is_file():
                            raise FileNotFoundError(video)
                        link_file(house / name, video)
                index.setdefault(path.parent.name, {})[f'{path.parent.name}/{path.name}'] = entries
        counts[split] = sum(len(v) for group in index.values() for v in group.values())
        if counts[split] != config['expected_counts'][split] or len(actual_houses[split]) != config['expected_houses'][split]:
            raise ValueError(f'Unexpected {split} partition size')
        write_json(target / split / 'valid_trajectory_index.json', index)
    if sources['train'] & sources['val'] or actual_houses['train'] & actual_houses['val']:
        raise ValueError('Training/validation overlap')
    return target, counts


def prepare(config):
    import numpy as np
    output = Path(config['output'])
    if (output / 'preparation.json').exists():
        saved = json.loads((output / 'preparation.json').read_text())
        stats_path = output / 'normalization.yaml'
        if saved['counts'] != config['expected_counts'] or hashlib.sha256(stats_path.read_bytes()).hexdigest() != saved['normalization_sha256']:
            raise ValueError('Existing preparation no longer matches its statistics or partition sizes')
        print('Preparation already complete; reusing this run-specific data view and statistics.')
        return
    target, counts = build_data_view(config)
    point_audit = None
    if config['training']['inputs']['point_prompts']:
        from lrl_molmospaces_extensions.training.inputs import audit_handle_annotations
        point_audit = audit_handle_annotations(target)
        write_json(output / 'handle_annotation_audit.json', point_audit)
    # Existing validator checks action lengths and decodes the first/middle/last
    # frames of all three videos; its --index-only operation leaves H5s unchanged.
    from lrl_molmospaces_extensions.dataset.prepare_training import TrainingDatasetPreparation
    validation = TrainingDatasetPreparation(target).run()
    if validation['trajectories'] != counts:
        raise ValueError('Validated index differs from expected partitions')
    from olmo.data.synthmanip_presets import ACTION_SPECS, ACTION_DATASET_KEYS, CAMERA_PRESETS, STATE_SPECS, STATE_INDICES
    from olmo.train_init_utils import compute_state_action_normalization_stats
    from olmo.data.robot_processing import RobotProcessorConfig
    preset = config['training']['action_preset']
    stats, action_mode, state_mode = compute_state_action_normalization_stats(
        data_paths=[str(target)], camera_names=CAMERA_PRESETS[config['training']['camera_preset']],
        action_move_group_names=list(ACTION_SPECS[preset]), action_spec=ACTION_SPECS[preset],
        action_keys=ACTION_DATASET_KEYS[preset], action_horizon=config['training']['action_horizon'],
        input_window_size=1, num_workers=config['resources']['prepare_cpus'],
        state_spec=STATE_SPECS[preset], state_indices=STATE_INDICES[preset])
    for values in stats.values():
        for array in values.values():
            if not np.isfinite(array).all():
                raise ValueError('Nonfinite normalization statistics')
    if len(stats['action']['q01']) != 20 or len(stats['observation.state']['min']) != 22:
        raise ValueError('Unexpected RBY1 action/state dimensions')
    stats_path = output / 'normalization.yaml'
    RobotProcessorConfig.from_stats(stats_by_repo={'synthmanip': stats}, default_repo_id='synthmanip',
        action_norm_mode=action_mode, state_norm_mode=state_mode).save(str(stats_path))
    write_json(output / 'preparation.json', {'counts': counts, 'houses': config['expected_houses'],
        'data_view': str(target), 'source': config['source_dataset'], 'validation': validation,
        'normalization_split': 'train only', 'normalization_sha256': hashlib.sha256(stats_path.read_bytes()).hexdigest(),
        'action_dimensions': 20, 'state_dimensions': 22, 'handle_annotation_audit': point_audit})


def command(config, target, preflight=False):
    train = config['training']
    output = Path(config['output'])
    folder = output / ('preflight' if preflight else 'model')
    args = [str(PROJECT.parent / 'envs/mlspaces/bin/torchrun'), '--nnodes=1', '--nproc-per-node=1',
        '--master_port=29522', str(PROJECT / 'scripts/train_house_molmobot.py'), config['initial_checkpoint'],
        '--data_paths', str(output / 'data'), '--seq_len', str(train['seq_len']),
        '--device_batch_size', str(train['microbatch']), '--global_batch_size', str(train['global_batch']),
        '--prefetch_factor', str(train['prefetch_factor']), '--num_workers', str(train['num_workers']),
        '--action_preset', train['action_preset'], '--camera_preset', train['camera_preset'],
        '--action_horizon', str(train['action_horizon']), '--n_action_steps', str(train['execute_horizon']),
        '--stats_path', str(output / 'normalization.yaml'), '--exp_name', config['run_name'] + ('_preflight' if preflight else ''),
        '--val_interval', str(4 if preflight else train['validation_interval']),
        '--val_max_examples', str(8 if preflight else train['validation_examples']), '--log_interval', '1' if preflight else '20']
    if train['inputs']['point_prompts']:
        args += ['--use_point_prompts', '--conditioning_frame', str(train.get('conditioning_frame', 0)),
                 '--max_points_in_conditioning_frame', '1']
    if train['inputs']['head_camera_warp']:
        args += ['--cameras_to_warp', 'head_camera']
    if train.get('image_augmentation', False):
        args += ['--img_aug']
    overrides = dict(train['overrides'])
    overrides.update({'save_folder': str(folder), 'max_duration': train['max_updates'], 'stop_at': target,
        'save_interval': 1000, 'save_interval_ephemeral': None if preflight else 250,
        'save_num_checkpoints_to_keep': 0 if preflight else 2,
        'checkpoint_retention_frequency': 5000, 'save_final_optim': not preflight,
        'save_final_unsharded_checkpoint': False, 'allow_resume': not preflight,
        'time_limit': 158400, 'canceled_check_interval': 10})
    for key, value in overrides.items():
        args.append('--' + key + '=' + ('null' if value is None else str(value).lower() if isinstance(value, bool) else str(value)))
    return args


def train(config, target, preflight=False, resume_preflight=False):
    output = Path(config['output'])
    if not (output / 'preparation.json').is_file():
        raise ValueError('Preparation has not passed')
    if not preflight:
        if target not in config['training']['stage_targets'] and not resume_preflight:
            raise ValueError('Unexpected training stage target')
        if not (output / 'preflight_passed.json').is_file():
            raise ValueError('GPU preflight has not passed')
        index = 0 if resume_preflight else config['training']['stage_targets'].index(target)
        if index:
            previous = config['training']['stage_targets'][index - 1]
            if not (output / 'model' / f'step{previous}' / 'train').is_dir():
                raise ValueError('Previous stage did not reach its checkpoint')
        if resume_preflight:
            saved = sorted(int(p.stem) for p in (output / 'stages').glob('*.json'))
            if not saved or target != saved[-1] + 10:
                raise ValueError('Resume preflight must continue ten updates past the last completed milestone')
    args = command(config, target, preflight)
    name = 'preflight' if preflight else 'resume_preflight' if resume_preflight else f'train_to_{target}'
    write_json(output / 'commands' / f'{name}.json', {'argv': args, 'cwd': str(BOT)})
    print(shlex.join(args), flush=True)
    env = dict(os.environ, LRL_HOUSE_TRAIN_RECIPE_JSON=json.dumps(config))
    if config['training'].get('input_audit'):
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    subprocess.run(args, cwd=BOT, check=True, env=env)
    resolved = yaml.safe_load((output / ('preflight' if preflight else 'model') / 'config.yaml').read_text())
    requested = config['training']
    if resolved['global_train_batch_size'] != requested['global_batch'] or resolved['device_train_microbatch_size'] != requested['microbatch'] or resolved['max_duration'] != requested['max_updates']:
        raise ValueError('Resolved trainer configuration differs from the requested recipe')
    if not resolved['ft_llm'] or resolved['ft_vit'] or resolved['ft_connector']:
        raise ValueError('Unexpected trainable components')
    if preflight:
        if requested.get('input_audit') and not (output / 'preflight/input_audit.json').is_file():
            raise ValueError('Actual-input audit did not pass')
        write_json(output / 'preflight_passed.json', {'steps': target, 'global_batch': 4,
            'microbatch': 1, 'max_duration': 20000, 'validation_examples': 8,
            'note': 'Disposable real-data training/validation test. Main training starts fresh from pretrained weights.'})
    else:
        checkpoint = output / 'model' / f'step{target}'
        if not (checkpoint / 'model_and_optim').is_dir() or not (checkpoint / 'train').is_dir():
            raise ValueError('Training exited without the required resumable checkpoint')
        if resume_preflight:
            write_json(output / 'resume_preflight_passed.json', {'completed_updates': target,
                'checkpoint': str(checkpoint), 'optimizer_reset': False})
        else:
            write_json(output / 'stages' / f'{target}.json', {'completed_updates': target, 'checkpoint': str(checkpoint)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--stage', choices=['prepare', 'preflight', 'resume-preflight', 'train'], required=True)
    parser.add_argument('--target', type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage == 'prepare':
        prepare(config)
    else:
        target = config['training']['preflight_updates'] if args.stage == 'preflight' else args.target
        train(config, target, args.stage == 'preflight', args.stage == 'resume-preflight')


if __name__ == '__main__':
    main()
