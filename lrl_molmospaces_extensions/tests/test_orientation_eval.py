import importlib.util
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

scripts = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location('orientation_eval', scripts / 'prepare_orientation_eval.py')
orientation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orientation)


def start(yaw=0):
    episode = {'robot': {'init_qpos': {'base': [2., 3., yaw], 'arm': [0.1, 0.2]}},
        'task': {'robot_base_pose': [2., 3., 0., math.cos(yaw/2), 0., 0., math.sin(yaw/2)],
                 'articulated_joint_reset_state': [0.03]}}
    return episode, {'initial_state': {'door_angle': 0.03}}


def test_zero_yaw_preserves_exact_episode_without_mutating_source():
    episode, ref = start(0.7)
    changed, reference = orientation.rotate_start(episode, ref, 0)
    assert changed == episode
    changed['robot']['init_qpos']['arm'][0] = 99
    assert episode['robot']['init_qpos']['arm'][0] == 0.1
    assert ref == {'initial_state': {'door_angle': 0.03}}


@pytest.mark.parametrize('yaw,offset', [(0.7, -20), (3.1, 20), (-3.1, -20)])
def test_rotation_is_about_fixed_base_center_and_wraps_consistently(yaw, offset):
    episode, ref = start(yaw)
    changed, reference = orientation.rotate_start(episode, ref, offset)
    pose = changed['task']['robot_base_pose']
    angle = changed['robot']['init_qpos']['base'][2]
    assert pose[:3] == episode['task']['robot_base_pose'][:3]
    assert changed['robot']['init_qpos']['arm'] == episode['robot']['init_qpos']['arm']
    assert changed['task']['articulated_joint_reset_state'] == [0.03]
    assert np.allclose([math.cos(angle), math.sin(angle)],
                       [math.cos(yaw+math.radians(offset)), math.sin(yaw+math.radians(offset))])
    quaternion_angle = 2 * math.atan2(pose[6], pose[3])
    assert abs(math.atan2(math.sin(quaternion_angle-angle), math.cos(quaternion_angle-angle))) < 1e-10
    assert reference['initial_state']['qpos'] == changed['robot']['init_qpos']


def test_inconsistent_world_and_joint_pose_is_rejected():
    episode, ref = start()
    episode['robot']['init_qpos']['base'][2] = 0.3
    with pytest.raises(ValueError, match='disagree'):
        orientation.rotate_start(episode, ref, 10)


def test_pilot_is_balanced_deterministic_and_covers_every_house():
    episodes = [{'house_index': house, 'language': {'task_description': direction + ' the door open'}}
                for house in range(12) for direction in ('Push', 'Pull')]
    indices = orientation.choose_starts(episodes)
    assert indices == orientation.choose_starts(episodes)
    assert len({episodes[i]['house_index'] for i in indices}) == 12
    assert sum(episodes[i]['language']['task_description'].startswith('Push') for i in indices) == 6


@pytest.mark.parametrize('second_model', ['house_20k', 'house_grounded_20k'])
def test_finalizer_applies_shared_mask_and_requires_zero_reference(tmp_path, monkeypatch, second_model):
    spec = importlib.util.spec_from_file_location('finalize_yaw', scripts / 'finalize_orientation_eval.py')
    finalize = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(finalize)
    root = tmp_path / 'candidates'
    refs = [{'index': i, 'source_opening_index': 7, 'yaw_offset_degrees': offset}
            for i, offset in enumerate((0, 10, 20))]
    write = orientation.write_json
    write(root/'shared/benchmark.json', [{'candidate': i} for i in range(3)])
    write(root/'shared/references.json', refs)
    write(root/'protocol.json', {'models': ['pretrained', second_model]})
    for label in ('pretrained', second_model):
        write(root/label/'benchmark.json', [{'candidate': i} for i in range(3)])
        write(root/label/'selection.json', {'count': 3})
    report = tmp_path/'report.json'
    write(report, {'complete': True, 'benchmark_sha256': hashlib.sha256((root/'shared/benchmark.json').read_bytes()).hexdigest(),
        'rows': [{'index': i, 'status': 'reset_verified_review_required'} for i in range(3)]})
    review = tmp_path/'review.json'
    data = {'validation_report': str(report), 'reviewed_before_policy_outcomes': True,
            'eligible_indices': [0, 1], 'exclusion_reasons': {'2': 'test-only exclusion'}}
    write(review, data)
    output = tmp_path/'eligible'
    monkeypatch.setattr(sys, 'argv', ['finalize', '--candidates', str(root), '--review', str(review), '--output', str(output)])
    finalize.main()
    assert json.loads((output/'pretrained/benchmark.json').read_text()) == json.loads((output/second_model/'benchmark.json').read_text())
    assert len(json.loads((output/'references.json').read_text())) == 2
    data['eligible_indices'] = [1]
    write(review, data)
    monkeypatch.setattr(sys, 'argv', ['finalize', '--candidates', str(root), '--review', str(review), '--output', str(tmp_path/'rejected')])
    with pytest.raises(ValueError, match='zero-yaw'):
        finalize.main()
