import copy
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('house_training', ROOT / 'scripts/run_house_training.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


def recipe():
    return training.load_config(ROOT / 'configs/nav_door_house_llm_20k.yaml')


def test_stages_share_the_20k_schedule_and_resume_only_main_training():
    config = recipe()
    pilot = training.command(config, 8, preflight=True)
    main = training.command(config, 5000)
    last = training.command(config, 20000)
    assert '--max_duration=20000' in pilot and '--max_duration=20000' in main
    assert '--stop_at=5000' in main and '--stop_at=20000' in last
    assert '--allow_resume=false' in pilot and '--allow_resume=true' in main
    assert '--save_final_optim=true' in main and '--checkpoint_retention_frequency=5000' in main
    assert pilot[pilot.index('--global_batch_size') + 1] == '4'
    assert pilot[pilot.index('--device_batch_size') + 1] == '1'
    assert '--use_point_prompts' not in main and '--cameras_to_warp' not in main


def make_source(tmp_path):
    config = copy.deepcopy(recipe())
    source = tmp_path / 'source'
    config.update(source_dataset=str(source), output=str(tmp_path / 'run'),
                  expected_counts={'train': 1, 'val': 1}, expected_houses={'train': 1, 'val': 1})
    for split, house in [('train', 'house_1'), ('val', 'house_2')]:
        directory = source / split / house
        (directory / 'other_cameras').mkdir(parents=True)
        with h5py.File(directory / 'trajectories.h5', 'w') as data:
            data.create_dataset('valid_traj_mask', data=[True])
            data.create_dataset('traj_0/success', data=[False, True])
            for camera in ['head_camera', 'wrist_camera_l', 'wrist_camera_r']:
                name = camera + '.mp4'
                data.create_dataset('traj_0/obs/sensor_data/' + camera, data=np.frombuffer(name.encode(), dtype=np.uint8))
                location = directory if camera == 'head_camera' else directory / 'other_cameras'
                (location / name).write_bytes(b'test-only-video-placeholder')
    training.write_json(source / 'split_manifest.json', {'houses': {'train': ['house_1'], 'val': ['house_2']}})
    return config


def test_data_view_resolves_wrist_files_without_changing_sources(tmp_path):
    config = make_source(tmp_path)
    source = Path(config['source_dataset'])
    before = {str(p): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    target, counts = training.build_data_view(config)
    assert counts == {'train': 1, 'val': 1}
    assert (target / 'train/house_1/wrist_camera_l.mp4').resolve() == source / 'train/house_1/other_cameras/wrist_camera_l.mp4'
    assert (target / 'train/house_1/trajectories.h5').is_symlink()
    assert json.loads((target / 'train/valid_trajectory_index.json').read_text())['house_1']['house_1/trajectories.h5'] == {'traj_0': 2}
    assert before == {str(p): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    training.build_data_view(config)  # Safe to resume interrupted preparation.


def test_reject_house_overlap_and_missing_camera(tmp_path):
    config = make_source(tmp_path)
    source = Path(config['source_dataset'])
    path = source / 'train/house_1/other_cameras/wrist_camera_r.mp4'
    path.unlink()
    with pytest.raises(FileNotFoundError):
        training.build_data_view(config)
    training.write_json(source / 'split_manifest.json', {'houses': {'train': ['house_1'], 'val': ['house_1']}})
    with pytest.raises(ValueError, match='overlap'):
        training.build_data_view(config)


def test_invalid_accumulation_configuration_fails_before_submission(tmp_path):
    config = copy.deepcopy(recipe())
    config['training']['microbatch'] = 3
    file = tmp_path / 'invalid.yaml'
    file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='divisible'):
        training.load_config(file)


def test_grounded_recipe_preserves_all_views_and_enables_explicit_conditioning():
    config = training.load_config(ROOT / 'configs/nav_door_house_grounded_20k.yaml')
    args = training.command(config, 8, preflight=True)
    assert '--use_point_prompts' in args and '--img_aug' in args
    assert args[args.index('--conditioning_frame')+1] == '0'
    assert args[args.index('--cameras_to_warp')+1] == 'head_camera'
    assert '--model.mm_preprocessor.image.max_images=4' in args
    assert '--model.num_flow_timestamps=8' in args
    assert config['initial_checkpoint'] == recipe()['initial_checkpoint']
    assert config['output'] != recipe()['output']


def test_grounded_recipe_rejects_dropped_conditioning_image(tmp_path):
    config = training.load_config(ROOT / 'configs/nav_door_house_grounded_20k.yaml')
    config['training']['overrides']['model.mm_preprocessor.image.max_images'] = 3
    path = tmp_path/'bad.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='discard'):
        training.load_config(path)
