"""MuJoCo snapshots and explicit reconstruction of legacy trajectory states."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


def model_signature(model):
    """Reject incompatible joint/body/actuator ordering before state assignment."""
    digest = hashlib.sha256()
    for array in (model.names, model.jnt_type, model.jnt_qposadr, model.jnt_dofadr,
                  model.actuator_trnid, model.body_parentid, model.jnt_range,
                  model.geom_type, model.geom_size, model.geom_pos, model.geom_quat,
                  model.geom_friction, model.body_mass, model.body_inertia,
                  model.dof_damping, model.actuator_gainprm, model.actuator_biasprm):
        digest.update(np.asarray(array).tobytes())
    digest.update(str((model.nq, model.nv, model.nu, model.na, model.nmocap)).encode())
    return digest.hexdigest()


@dataclass
class PhysicsSnapshot:
    metadata: dict
    state: np.ndarray
    body_pos: np.ndarray
    body_quat: np.ndarray

    @classmethod
    def capture(cls, model, data, source):
        import mujoco
        spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        state = np.empty(mujoco.mj_stateSize(model, spec))
        mujoco.mj_getState(model, data, state, spec)
        return cls({"signature": model_signature(model), "state_spec": spec,
                    "mujoco_version": mujoco.__version__, "source": source},
                   state, model.body_pos.copy(), model.body_quat.copy())

    def save(self, path):
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(self.metadata), state=self.state,
                                body_pos=self.body_pos, body_quat=self.body_quat)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(json.loads(str(data["metadata"])), data["state"].copy(),
                       data["body_pos"].copy(), data["body_quat"].copy())

    def restore(self, model, data, source):
        import mujoco
        if self.metadata["signature"] != model_signature(model):
            raise ValueError("Snapshot was captured with an incompatible compiled model")
        if self.metadata["mujoco_version"] != mujoco.__version__:
            raise ValueError("Snapshot MuJoCo version mismatch")
        identity = ("source_h5", "traj_key", "frame")
        if any(self.metadata["source"].get(key) != source.get(key) for key in identity):
            raise ValueError("Snapshot source/frame does not match the selected recovery seed")
        spec = self.metadata["state_spec"]
        if self.state.shape != (mujoco.mj_stateSize(model, spec),):
            raise ValueError("Invalid integration-state size")
        if self.body_pos.shape != model.body_pos.shape or self.body_quat.shape != model.body_quat.shape:
            raise ValueError("Invalid model placement arrays")
        if not all(np.isfinite(array).all() for array in (self.state, self.body_pos, self.body_quat)):
            raise ValueError("Nonfinite physics snapshot")
        model.body_pos[:] = self.body_pos
        model.body_quat[:] = self.body_quat
        mujoco.mj_setState(model, data, self.state, spec)
        mujoco.mj_forward(model, data)
        origin = self.metadata.get("restoration_origin", "live_capture")
        return f"physics_snapshot_with_reset_expert_controllers (origin: {origin})"


def restore_recorded_state(task, seed, allow_reconstruction=False, snapshot=None):
    """Restore before task.reset() records the recovery's initial observation."""
    import mujoco
    env = task.env
    model, data = env.current_model, env.current_data
    robot = env.current_robot
    if snapshot is not None:
        mode = PhysicsSnapshot.load(snapshot).restore(model, data, seed.summary())
    else:
        if not allow_reconstruction:
            raise ValueError("Legacy H5 lacks a full physics snapshot; pass --allow-reconstruction explicitly")
        view = robot.robot_view
        if set(seed.qpos) != set(view.move_group_ids()):
            raise ValueError("Recorded robot move groups do not match the loaded robot")
        data.qvel[:] = 0
        data.qacc_warmstart[:] = 0
        data.qfrc_applied[:] = 0
        data.xfrc_applied[:] = 0
        for name, value in seed.qpos.items():
            group = view.get_move_group(name)
            if np.asarray(value).shape != group.joint_pos.shape or np.asarray(seed.qvel[name]).shape != group.joint_vel.shape:
                raise ValueError(f"Recorded joint dimensions do not match: {name}")
            group.joint_pos = np.asarray(value)
            group.joint_vel = np.asarray(seed.qvel[name])
        hinge = task.door_object.get_hinge_joint_index()
        task.door_object.set_joint_position(hinge, seed.door_angle)
        mujoco.mj_forward(model, data)
        # Pose reconstruction must not silently put the robot at its episode start.
        from molmo_spaces.utils.pose import pose_mat_to_7d
        pose = pose_mat_to_7d(view.base.pose)
        if not np.allclose(pose[:3], seed.base_pose[:3], atol=2e-3):
            raise ValueError("Restored robot world position differs from recorded frame")
        if not np.isclose(abs(np.dot(pose[3:], seed.base_pose[3:])), 1, atol=2e-3):
            raise ValueError("Restored robot orientation differs from recorded frame")
        mode = "reconstructed_robot_qpos_qvel_and_target_door"
    for controller in robot.controllers.values():
        controller.reset()
    task.door_opened = False
    task.current_door_joint_state = np.array([seed.door_angle])
    if not np.isclose(task.door_object.get_joint_position(task.door_object.get_hinge_joint_index()),
                      seed.door_angle, atol=2e-5):
        raise ValueError("Restored target-door angle differs from recorded frame")
    # freeze_task_config reads these fields into newly exported obs_scene.
    # Future replay must begin at the recovery start, not the old episode start.
    task.config.task_config.articulated_joint_reset_state = np.array([seed.door_angle])
    task.config.task_config.robot_base_pose = np.asarray(seed.base_pose)
    task.refresh_door_opening_side()
    env.camera_manager.registry.update_all_cameras(env)
    for name, value in seed.qpos.items():
        if not np.allclose(robot.robot_view.get_move_group(name).joint_pos, value, atol=2e-5):
            raise ValueError(f"Restoration mismatch for {name}")
    if task.judge_success() or task.handle_grasped():
        raise ValueError("Restored seed already succeeds or has a handle grasp")
    return mode
