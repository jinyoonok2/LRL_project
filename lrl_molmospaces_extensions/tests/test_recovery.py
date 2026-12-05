import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import h5py
import mujoco
import numpy as np
import pytest

from lrl_molmospaces_extensions.recovery.source import RecoverySeed, check_split_provenance
from lrl_molmospaces_extensions.recovery.state import PhysicsSnapshot, restore_recorded_state
from lrl_molmospaces_extensions.recovery.policy import RecoveryController
from lrl_molmospaces_extensions.recovery.export import attach_video_references, publish_recovery


def json_rows(group, key, rows):
    values = [json.dumps(row).encode() for row in rows]
    group.create_dataset(key, data=np.array([np.frombuffer(v.ljust(1000, b'\0'), dtype=np.uint8) for v in values]))


@pytest.fixture
def failed_rollout(tmp_path):
    folder = tmp_path / 'house_25'
    folder.mkdir()
    path = folder / 'rollout.h5'
    with h5py.File(path, 'w') as file:
        t = file.create_group('traj_0')
        t.create_dataset('success', data=np.zeros(12, dtype=bool))
        t.create_dataset('obs_scene', data=json.dumps({'policy_dt_ms': 100}))
        json_rows(t, 'obs/agent/qpos', [{'base': [10, 0, 0]}] * 12)
        json_rows(t, 'obs/agent/qvel', [{'base': [0, 0, 0]}] * 12)
        json_rows(t, 'obs/extra/door_state', [{'joint_angle': [0], 'handle_position': [10.2, 0, 1]}] * 12)
        json_rows(t, 'obs/extra/task_info', [{'handle_grasped': False}] * 12)
        json_rows(t, 'actions/commanded_action', [{'right_gripper': -100}] * 3 + [{'right_gripper': 100}] * 9)
        t.create_dataset('obs/extra/robot_base_pose', data=np.array([[10, 0, 0, 1, 0, 0, 0]] * 12, dtype=float))
        for side in ['left', 'right']:
            t.create_dataset(f'obs/extra/{side}_tcp_pose', data=[[.2, 0, 1, 1, 0, 0, 0]] * 12)
            t.create_dataset(f'obs/extra/rby1_{side}_grasp_state', data=np.zeros((12, 1), dtype=np.uint8))
    return path


def test_select_failed_close_transforms_robot_relative_tcp(failed_rollout):
    seed = RecoverySeed.load(failed_rollout)
    assert seed.frame == 7 and seed.arm == 'right'
    assert seed.house == 25 and seed.selection.startswith('sustained_close')


def test_rotation_is_used_for_near_handle_selection(failed_rollout):
    with h5py.File(failed_rollout, 'a') as file:
        t = file['traj_0']
        t['obs/extra/robot_base_pose'][:] = [[10, 0, 0, np.sqrt(.5), 0, 0, np.sqrt(.5)]] * 12
        del t['obs/extra/door_state']
        json_rows(t, 'obs/extra/door_state', [{'joint_angle': [0], 'handle_position': [10, .2, 1]}] * 12)
    assert RecoverySeed.load(failed_rollout, max_distance=.05).frame == 7


@pytest.mark.parametrize('kind', ['success', 'grasp', 'no_close', 'far_handle'])
def test_invalid_auto_candidates_are_rejected(failed_rollout, kind):
    with h5py.File(failed_rollout, 'a') as file:
        t = file['traj_0']
        if kind == 'success':
            t['success'][:] = True
        elif kind == 'grasp':
            t['obs/extra/rby1_right_grasp_state'][:] = 1
        elif kind == 'no_close':
            del t['actions/commanded_action']
            json_rows(t, 'actions/commanded_action', [{'right_gripper': -100}] * 12)
        else:
            t['obs/extra/right_tcp_pose'][:] = [[-4, 0, 1, 1, 0, 0, 0]] * 12
    with pytest.raises(ValueError, match='No near-handle'):
        RecoverySeed.load(failed_rollout)


@pytest.mark.parametrize('frame', [-1, 12])
def test_manual_frame_bounds(failed_rollout, frame):
    with pytest.raises(ValueError, match='Frame must'):
        RecoverySeed.load(failed_rollout, frame=frame)


def test_manual_success_and_grasp_are_rejected(failed_rollout):
    with h5py.File(failed_rollout, 'a') as file:
        file['traj_0/success'][5] = True
    with pytest.raises(ValueError, match='precede opening'):
        RecoverySeed.load(failed_rollout, frame=8)


def test_held_out_provenance_cannot_become_training_data(tmp_path):
    train = tmp_path / 'train' / 'house_1'
    train.mkdir(parents=True)
    src = train / 'training.h5'
    src.touch()
    check_split_provenance('train', src, train.parent)
    held_out = tmp_path / 'val' / 'house_1' / 'held_out.h5'
    with pytest.raises(ValueError, match='not in the allowed'):
        check_split_provenance('train', held_out, train.parent)
    with pytest.raises(ValueError, match='requires'):
        check_split_provenance('train', None, None)
    check_split_provenance('inspect', held_out, None)


def test_snapshot_restores_physics_and_rejects_wrong_frame(tmp_path):
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint name="j" type="slide"/><geom type="sphere" size=".1"/></body></worldbody><actuator><motor joint="j"/></actuator></mujoco>')
    data = mujoco.MjData(model)
    data.qpos[0], data.qvel[0], data.ctrl[0], data.time = .2, .3, .4, 1.2
    source = {'frame': 7}
    snapshot = PhysicsSnapshot.capture(model, data, source)
    path = tmp_path / 'snapshot.npz'
    snapshot.save(path)
    mujoco.mj_resetData(model, data)
    restored = PhysicsSnapshot.load(path)
    restored.restore(model, data, source)
    np.testing.assert_allclose([data.qpos[0], data.qvel[0], data.ctrl[0], data.time], [.2, .3, .4, 1.2])
    with pytest.raises(ValueError, match='source/frame'):
        restored.restore(model, data, {'frame': 8})
    different = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint name="different"/><geom size=".1"/></body></worldbody></mujoco>')
    with pytest.raises(ValueError, match='incompatible'):
        restored.restore(different, mujoco.MjData(different), source)


def test_release_precedes_expert_replanning_and_reset():
    commands = []
    delegate = SimpleNamespace(
        config=SimpleNamespace(policy_config=SimpleNamespace(left_gripper_open_command={'left_gripper': -100}, right_gripper_open_command={'right_gripper': -100})),
        reset=lambda: commands.append('reset'), get_action=lambda obs: commands.append('expert') or {'right_arm': [1]},
        get_phase=lambda: 'REACH_PRE_GRASP', get_all_phases=lambda: {'REACH_PRE_GRASP': 1}, is_done=False,
    )
    view = SimpleNamespace(get_noop_ctrl_dict=lambda: {'base': [0, 0, 0]})
    task = SimpleNamespace(env=SimpleNamespace(current_robot=SimpleNamespace(robot_view=view)),
                           judge_success=lambda: False, handle_grasped=lambda: False)
    controller = RecoveryController(task, delegate, {}, release_steps=2)
    controller.reset()
    assert controller.get_action(None)['right_gripper'] == -100
    assert controller.get_action(None)['left_gripper'] == -100
    assert commands == ['reset']
    assert controller.get_action(None) == {'right_arm': [1]}
    controller.reset()
    assert controller.get_phase() == 'release_failed_grasp'


def test_successful_grasp_is_held_for_quality_check():
    delegate = SimpleNamespace(_get_gripper_close_command=lambda: {'right_gripper': 100},
                               get_action=lambda obs: pytest.fail('Must not release a successful grasp'))
    view = SimpleNamespace(get_noop_ctrl_dict=lambda: {'base': [0, 0, 0]})
    task = SimpleNamespace(env=SimpleNamespace(current_robot=SimpleNamespace(robot_view=view)),
                           judge_success=lambda: True, handle_grasped=lambda: True)
    controller = RecoveryController(task, delegate, {}, release_steps=1)
    controller.release_count = 1
    assert controller.get_action(None)['right_gripper'] == 100
    assert controller.get_phase() == 'verify_successful_grasp'


@pytest.fixture
def recovery_export(tmp_path):
    import imageio_ffmpeg
    folder = tmp_path / 'attempt'
    folder.mkdir()
    video = folder / 'head.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-f', 'lavfi',
                    '-i', 'color=c=blue:s=32x32:r=10', '-frames:v', '3',
                    '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p', str(video)], check=True)
    for name in ['left.mp4', 'right.mp4']:
        shutil.copy2(video, folder / name)
    h5 = folder / 'recovery.h5'
    with h5py.File(h5, 'w') as data:
        data.create_dataset('valid_traj_mask', data=[True])
        t = data.create_group('traj_0')
        t.create_dataset('obs/agent/qpos', data=np.zeros((3, 100), dtype=np.uint8))
        t.create_dataset('actions/commanded_action', data=np.zeros((3, 100), dtype=np.uint8))
        for camera, name in [('head_camera', 'head.mp4'), ('wrist_camera_l', 'left.mp4'), ('wrist_camera_r', 'right.mp4')]:
            t.create_dataset(f'obs/sensor_data/{camera}', data=np.frombuffer(name.encode(), dtype=np.uint8))
    return folder, h5


def test_published_recovery_has_all_videos_and_refuses_overwrite(recovery_export, tmp_path):
    folder, h5 = recovery_export
    destination = tmp_path / 'train/house_1'
    result = publish_recovery(folder, destination, h5)
    assert result.read_bytes() == h5.read_bytes()
    assert len(list(destination.glob('*.mp4'))) == 3
    with pytest.raises(FileExistsError):
        publish_recovery(folder, destination, h5)
    assert result.read_bytes() == h5.read_bytes()


def test_invalid_alignment_does_not_publish_any_training_record(recovery_export, tmp_path):
    folder, h5 = recovery_export
    with h5py.File(h5, 'a') as data:
        del data['traj_0/obs/agent/qpos']
        data.create_dataset('traj_0/obs/agent/qpos', data=np.zeros((4, 100), dtype=np.uint8))
        del data['traj_0/actions/commanded_action']
        data.create_dataset('traj_0/actions/commanded_action', data=np.zeros((4, 100), dtype=np.uint8))
    destination = tmp_path / 'train/house_1'
    with pytest.raises(ValueError, match='video alignment'):
        publish_recovery(folder, destination, h5)
    assert not destination.exists()


def test_legacy_restoration_requires_opt_in_and_freezes_recovery_start():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint type="slide" axis="1 0 0"/><geom size=".1"/></body><body><joint type="hinge"/><geom size=".1"/></body></worldbody></mujoco>')
    data = mujoco.MjData(model)
    class Group:
        @property
        def joint_pos(self):
            return data.qpos[:1]
        @joint_pos.setter
        def joint_pos(self, values):
            data.qpos[:1] = values
        @property
        def joint_vel(self):
            return data.qvel[:1]
        @joint_vel.setter
        def joint_vel(self, values):
            data.qvel[:1] = values
    class Base:
        @property
        def pose(self):
            value = np.eye(4)
            value[0, 3] = data.qpos[0]
            return value
    group = Group()
    view = SimpleNamespace(base=Base(), move_group_ids=lambda: ['base'], get_move_group=lambda name: group)
    robot = SimpleNamespace(robot_view=view, controllers={})
    env = SimpleNamespace(current_model=model, current_data=data, current_robot=robot,
                          camera_manager=SimpleNamespace(registry=SimpleNamespace(update_all_cameras=lambda env: None)))
    door = SimpleNamespace(get_hinge_joint_index=lambda: 1, set_joint_position=lambda index, value: data.qpos.__setitem__(index, value),
                           get_joint_position=lambda index: data.qpos[index])
    config = SimpleNamespace(task_config=SimpleNamespace(articulated_joint_reset_state=[0], robot_base_pose=[0]*7))
    task = SimpleNamespace(env=env, door_object=door, config=config, refresh_door_opening_side=lambda: None,
                           judge_success=lambda: False, handle_grasped=lambda: False)
    seed = SimpleNamespace(qpos={'base': [.2]}, qvel={'base': [.3]}, door_angle=.1,
                           base_pose=[.2, 0, 0, 1, 0, 0, 0])
    with pytest.raises(ValueError, match='allow-reconstruction'):
        restore_recorded_state(task, seed)
    restore_recorded_state(task, seed, allow_reconstruction=True)
    np.testing.assert_allclose(data.qpos, [.2, .1])
    assert data.qvel[0] == .3
    np.testing.assert_allclose(config.task_config.articulated_joint_reset_state, [.1])
    np.testing.assert_allclose(config.task_config.robot_base_pose, seed.base_pose)


def test_memory_saving_export_reconnects_rgb_videos(recovery_export, tmp_path):
    folder, h5 = recovery_export
    suffix = '_sample'
    for camera in ['head_camera', 'wrist_camera_l', 'wrist_camera_r']:
        shutil.copy2(folder / 'head.mp4', folder / f'episode_00000000_{camera}{suffix}.mp4')
    with h5py.File(h5, 'a') as data:
        del data['traj_0/obs/sensor_data']
    attach_video_references(h5, folder, suffix)
    with h5py.File(h5) as data:
        group = data['traj_0/obs/sensor_data']
        assert set(group) == {'head_camera', 'wrist_camera_l', 'wrist_camera_r'}
        assert group['head_camera'][()].tobytes().decode().rstrip('\0') == 'episode_00000000_head_camera_sample.mp4'
    assert publish_recovery(folder, tmp_path / 'accepted', h5).exists()


def batch_manifest(tmp_path, failed_rollout, original=None):
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps([{'index': 33, 'model_h5': str(failed_rollout),
                                'source': {'h5_file': str(original or failed_rollout)}}]))
    return path


def test_batch_selection_uses_actual_metrics_and_deduplicates(failed_rollout, tmp_path):
    from lrl_molmospaces_extensions.recovery.batch import select_cases
    manifest = batch_manifest(tmp_path, failed_rollout)
    plan = select_cases([manifest, manifest])
    assert len(plan['cases']) == 1 and len(plan['skipped']) == 1
    assert plan['cases'][0]['frame'] == 7
    assert plan['cases'][0]['original_grasp_frames'] == 0
    with h5py.File(failed_rollout, 'a') as data:
        data['traj_0/success'][11] = True
        data['traj_0/obs/extra/rby1_right_grasp_state'][10:] = 1
    plan = select_cases([manifest], min_grasp_frames=2)
    assert not plan['cases']
    assert 'Already opened' in plan['skipped'][0]['reason']


def test_batch_rejects_validation_sources_for_training(failed_rollout, tmp_path):
    from lrl_molmospaces_extensions.recovery.batch import select_cases
    train = tmp_path / 'train/house_25'
    train.mkdir(parents=True)
    original = train / 'original.h5'
    original.touch()
    manifest = batch_manifest(tmp_path, failed_rollout)
    assert not select_cases([manifest], 'train', train.parent)['cases']
    manifest = batch_manifest(tmp_path, failed_rollout, original)
    assert len(select_cases([manifest], 'train', train.parent)['cases']) == 1
    with pytest.raises(ValueError, match='partition'):
        select_cases([manifest], 'train')


def test_batch_skips_failures_without_recoverable_close(failed_rollout, tmp_path):
    from lrl_molmospaces_extensions.recovery.batch import select_cases
    manifest = batch_manifest(tmp_path, failed_rollout)
    with h5py.File(failed_rollout, 'a') as data:
        data['traj_0/obs/extra/right_tcp_pose'][:] = [[-4, 0, 0, 1, 0, 0, 0]] * 12
    plan = select_cases([manifest])
    assert not plan['cases'] and 'No near-handle' in plan['skipped'][0]['reason']


def test_batch_publishes_and_resumes_completed_child(failed_rollout, recovery_export, tmp_path):
    from lrl_molmospaces_extensions.recovery.batch import select_cases, run_batch
    manifest = batch_manifest(tmp_path, failed_rollout)
    plan = select_cases([manifest])
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    identifier = plan['cases'][0]['seed_id']
    args = SimpleNamespace(plan=plan_path, output=tmp_path / 'batch', attempts=2,
        max_steps=1000, release_steps=5, pregrasp_distance=-.18, seed=42,
        allow_reconstruction=True, resume=False, limit=None)
    # Simulate a completed GPU child while preserving real export validation.
    folder, h5 = recovery_export
    with h5py.File(h5, 'a') as data:
        data.create_dataset('traj_0/success', data=[False, False, True])
    import lrl_molmospaces_extensions.recovery.batch as batch
    original_run = batch.subprocess.run
    def completed_child(command, **kwargs):
        child_root = Path(command[command.index('--output') + 1])
        report_path = child_root / 'attempts' / identifier / 'recovery_report.json'
        batch.write_json(report_path, {'status': 'accepted', 'attempts': [
            {'accepted': True, 'accepted_h5': str(h5), 'opening_success': True, 'grasp_frames': 52}]})
        return SimpleNamespace(returncode=0)
    batch.subprocess.run = completed_child
    try:
        report = run_batch(args)
        assert report['accepted_trajectories'] == 1
        index = json.loads((args.output / 'inspection/accepted/valid_trajectory_index.json').read_text())
        assert index['house_25']['house_25/recovery.h5']['traj_0'] == 3
        args.resume = True
        assert run_batch(args)['processed_cases'] == 1
        args.seed += 1
        with pytest.raises(ValueError, match='same plan'):
            run_batch(args)
        assert not (args.output / '.batch.lock').exists()
    finally:
        batch.subprocess.run = original_run


def test_batch_records_child_crash_and_refuses_concurrent_writer(failed_rollout, tmp_path, monkeypatch):
    import lrl_molmospaces_extensions.recovery.batch as batch
    plan = batch.select_cases([batch_manifest(tmp_path, failed_rollout)])
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    args = SimpleNamespace(plan=plan_path, output=tmp_path / 'batch', attempts=2,
        max_steps=1000, release_steps=5, pregrasp_distance=-.18, seed=42,
        allow_reconstruction=True, resume=False, limit=None)
    monkeypatch.setattr(batch.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=137))
    report = batch.run_batch(args)
    entry = report['cases'][plan['cases'][0]['seed_id']]
    assert entry['process_exit'] == 137 and entry['status'] == 'error'
    assert not entry['accepted'] and report['accepted_trajectories'] == 0
    lock = args.output / '.batch.lock'
    lock.touch()
    with pytest.raises(FileExistsError):
        batch.run_batch(args)
    assert lock.exists()
