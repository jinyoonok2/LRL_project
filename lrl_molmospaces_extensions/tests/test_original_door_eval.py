import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('original_door_eval', Path(__file__).resolve().parents[2] / 'scripts/run_original_door_eval.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_episode_command_honors_matched_horizon_and_stopping():
    selection = {'checkpoint': '/model', 'eval_config': 'module:Config', 'horizon': 1000,
        'episode_horizons': {'1': 2300}, 'terminate_upon_success': False}
    command = evaluation.episode_command(selection, Path('/benchmark'), Path('/output'), 1)
    assert command[command.index('--task_horizon') + 1] == '2300'
    assert '--terminate_upon_success' not in command
    selection['terminate_upon_success'] = True
    command = evaluation.episode_command(selection, Path('/benchmark'), Path('/output'), 0)
    assert command[command.index('--task_horizon') + 1] == '1000'
    assert '--terminate_upon_success' in command


def test_balanced_selection_is_disjoint_and_repeatable():
    episodes = [{'language': {'task_description': direction + ' the door open'}}
                for direction in ['push'] * 10 + ['pull'] * 10]
    indices = evaluation.select_indices(episodes, count=10)
    assert indices == evaluation.select_indices(episodes, count=10)
    assert len(set(indices)) == 10
    assert sum(i < 10 for i in indices) == 5
    with pytest.raises(ValueError):
        evaluation.select_indices(episodes, count=30)


@pytest.mark.parametrize('opens,count,label', [(True,30,'opened_with_grasp'),
    (True,29,'opened_without_qualifying_grasp'), (False,30,'did_not_open')])
def test_classification_requires_opening_and_threshold(tmp_path, opens, count, label):
    path = tmp_path / 'rollout.h5'
    with h5py.File(path, 'w') as data:
        data.create_dataset('traj_0/success', data=[False] * 10 + [opens] * 30)
        data.create_dataset('traj_0/obs/extra/rby1_right_grasp_state',
                            data=[1] * count + [0] * (40-count))
    result = evaluation.classify(path)
    assert result['label'] == label
    assert result['grasp_qualified_success'] == (label == 'opened_with_grasp')
    assert result['longest_consecutive_grasp_frames'] == count
    if opens:
        assert result['grasp_frames_through_first_success'] == 11
        assert result['grasp_frames_after_first_success'] == count - 11


def test_missing_grasp_signal_is_error_not_zero(tmp_path):
    path = tmp_path / 'rollout.h5'
    with h5py.File(path, 'w') as data:
        data.create_dataset('traj_0/success', data=[True])
    with pytest.raises(ValueError, match='No recorded grasp'):
        evaluation.classify(path)


def test_reference_classification_uses_selected_trajectory(tmp_path):
    path = tmp_path / 'expert.h5'
    with h5py.File(path, 'w') as data:
        for name, success, grasp in [('traj_0', False, 0), ('traj_1', True, 1)]:
            data.create_dataset(name + '/success', data=[success] * 40)
            data.create_dataset(name + '/obs/extra/rby1_right_grasp_state', data=[grasp] * 40)
    assert evaluation.classify(path)['label'] == 'did_not_open'
    assert evaluation.classify(path, trajectory_key='traj_1')['label'] == 'opened_with_grasp'


def test_incomplete_summary_does_not_count_errors_as_task_failures(tmp_path):
    benchmark = tmp_path / 'benchmark'
    evaluation.write_json(benchmark / 'selection.json', {'count': 4})
    output = tmp_path / 'output'
    evaluation.write_json(output / 'shard_0/episode_000.json', {'index': 0, 'status': 'completed',
        'opening_success': True, 'grasp_qualified_success': True})
    evaluation.write_json(output / 'shard_0/episode_001.json', {'index': 1, 'status': 'error'})
    evaluation.summarize(benchmark, output)
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['completed'] == 1 and summary['process_or_classification_errors'] == 1
    assert summary['missing'] == 2 and summary['did_not_open'] == 0
    assert summary['opening_rate_among_completed'] == 1 and not summary['complete']


def test_opening_reset_verification_rejects_navigation_start(tmp_path):
    path = tmp_path / 'rollout.h5'
    def encoded(value):
        return np.frombuffer(json.dumps(value).encode(), dtype=np.uint8)
    with h5py.File(path, 'w') as data:
        data.create_dataset('traj_0/obs/agent/qpos', data=[encoded({'base': [1, 2, 0]})])
        data.create_dataset('traj_0/obs/extra/robot_base_pose', data=[[1, 2, 0, 1, 0, 0, 0]])
        data.create_dataset('traj_0/obs/extra/door_state', data=[encoded({'joint_angle': [0]})])
        data.create_dataset('traj_0/success', data=[False])
    reference = {'initial_state': {'qpos': {'base': [1, 2, 0]},
        'base_pose': [1, 2, 0, 1, 0, 0, 0], 'door_angle': 0}}
    assert 'verified' in evaluation.verify_initial_state(path, reference)
    reference['initial_state']['qpos']['base'] = [0, 0, 0]
    with pytest.raises(ValueError, match='joint positions'):
        evaluation.verify_initial_state(path, reference)


def test_handle_only_ignores_contact_with_other_objects(tmp_path):
    path = tmp_path / 'rollout.h5'
    with h5py.File(path, 'w') as data:
        data.create_dataset('traj_0/success', data=[True] * 40)
        data.create_dataset('traj_0/obs/extra/rby1_right_grasp_state', data=[1] * 40)
        info = np.frombuffer(b'{"handle_grasped": false}', dtype=np.uint8)
        data.create_dataset('traj_0/obs/extra/task_info', data=[info] * 40)
    assert evaluation.classify(path)['grasp_qualified_success']
    assert not evaluation.classify(path, handle_only=True)['grasp_qualified_success']
