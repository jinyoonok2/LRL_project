"""Select recoverable failed-grasp states without loading the simulator."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def json_row(dataset, index):
    raw = dataset[index]
    if isinstance(raw, np.ndarray):
        raw = raw.tobytes()
    if isinstance(raw, bytes):
        raw = raw.decode().rstrip("\0")
    return json.loads(raw) if raw else {}


def grasp_mask(trajectory):
    length = len(trajectory["success"])
    mask = np.zeros(length, dtype=bool)
    for key in ("rby1_left_grasp_state", "rby1_right_grasp_state"):
        if f"obs/extra/{key}" in trajectory:
            mask |= np.asarray(trajectory[f"obs/extra/{key}"]).reshape(length) > 0
    if "obs/extra/task_info" in trajectory:
        info = trajectory["obs/extra/task_info"][:]
        for i in range(length):
            mask[i] |= bool(json_row(info, i).get("handle_grasped"))
    return mask


def select_failed_grasp(trajectory, confirm_frames=5, max_distance=0.35):
    """Find sustained close commands near a handle without observed grasp.

    Action row i is observed at state row i, after the preceding command.
    This is a candidate detector, not proof of a physical grasp attempt.
    """
    if confirm_frames < 1 or max_distance <= 0:
        raise ValueError("Positive confirmation window and handle distance required")
    n = len(trajectory["success"])
    grasp = grasp_mask(trajectory)
    success = np.asarray(trajectory["success"], dtype=bool)
    # Read compressed JSON datasets once rather than decompressing the same
    # chunks for every frame/window during large batch selection.
    actions = trajectory["actions/commanded_action"][:]
    close = {side: np.zeros(len(actions), dtype=bool) for side in ("left", "right")}
    for i in range(len(actions)):
        command = json_row(actions, i)
        for side in close:
            value = command.get(f"{side}_gripper")
            close[side][i] = value is not None and float(np.asarray(value).reshape(-1)[0]) > 0
    doors = trajectory["obs/extra/door_state"][:]
    bases = trajectory["obs/extra/robot_base_pose"][:]
    tcp_poses = {side: trajectory[f"obs/extra/{side}_tcp_pose"][:]
                 for side in ("left", "right")}
    for start in range(1, min(n, len(actions)) - confirm_frames + 1):
        stop = start + confirm_frames
        if success[:stop].any() or grasp[start:stop].any():
            continue
        for side in ("left", "right"):
            if not close[side][start:stop].all():
                continue
            handle = np.asarray(json_row(doors, stop - 1)["handle_position"])
            # RBY1TCPPoseSensor stores a robot-relative pose despite its
            # world-coordinate docstring; the handle position is world-frame.
            base = np.asarray(bases[stop - 1])
            local_tcp = np.asarray(tcp_poses[side][stop - 1])[:3]
            tcp = base[:3] + Rotation.from_quat(base[3:], scalar_first=True).apply(local_tcp)
            if np.linalg.norm(tcp - handle) <= max_distance:
                return stop - 1, side
    raise ValueError("No near-handle failed-close candidate; inspect video and select --frame explicitly")


@dataclass
class RecoverySeed:
    h5_path: Path
    traj_key: str
    frame: int
    house: int
    scene: dict
    qpos: dict
    qvel: dict
    door_angle: float
    base_pose: list
    arm: str | None
    selection: str
    length: int

    @classmethod
    def load(cls, path, traj_key="traj_0", frame=None, confirm_frames=5, max_distance=0.35):
        path = Path(path).resolve()
        with h5py.File(path) as src:
            t = src[traj_key]
            n = len(t["success"])
            arm = None
            if frame is None:
                frame, arm = select_failed_grasp(t, confirm_frames, max_distance)
                selection = "sustained_close_near_handle_without_recorded_grasp"
            else:
                selection = "manual_inspection"
            if not 0 <= frame < n:
                raise ValueError(f"Frame must be within [0, {n - 1}]")
            if np.asarray(t["success"][:frame + 1]).any():
                raise ValueError("Recovery starts must precede opening success")
            if grasp_mask(t)[frame]:
                raise ValueError("Selected frame already has recorded grasp")
            qpos = json_row(t["obs/agent/qpos"], frame)
            qvel = json_row(t["obs/agent/qvel"], frame)
            if set(qpos) != set(qvel) or not qpos:
                raise ValueError("Complete recorded robot positions and velocities are required")
            for key in qpos:
                if not np.isfinite(qpos[key]).all() or not np.isfinite(qvel[key]).all():
                    raise ValueError(f"Nonfinite robot state: {key}")
            scene = json_row(t["obs_scene"], ())
            door = json_row(t["obs/extra/door_state"], frame)
            angle = float(np.asarray(door["joint_angle"]).reshape(-1)[0])
            base_pose = np.asarray(t["obs/extra/robot_base_pose"][frame]).tolist()
            house_dir = next((p for p in path.parents if p.name.startswith("house_")), None)
            if house_dir is None or not np.isfinite(angle) or not np.isfinite(base_pose).all():
                raise ValueError("A house_* source directory and finite door/base state are required")
            return cls(path, traj_key, int(frame), int(house_dir.name.split("_")[1]),
                       scene, qpos, qvel, angle, base_pose, arm, selection, n)

    @property
    def identifier(self):
        raw = f"{self.h5_path}:{self.traj_key}:{self.frame}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]

    def summary(self):
        return {"source_h5": str(self.h5_path), "traj_key": self.traj_key,
                "frame": self.frame, "house": self.house, "arm": self.arm,
                "selection": self.selection, "door_angle": self.door_angle,
                "seed_id": self.identifier}


def check_split_provenance(purpose, source_episode, allowed_root):
    """Held-out examples can be inspected, but never silently become training data."""
    if purpose == "inspect":
        return
    if purpose not in {"train", "val"} or source_episode is None or allowed_root is None:
        raise ValueError("Dataset export requires source-episode provenance and --allowed-source-root")
    root = Path(allowed_root)
    if root.name != purpose:
        raise ValueError(f"Expected a {purpose}/ source partition")
    allowed = {p.resolve() for p in root.glob("house_*/*.h5")}
    if Path(source_episode).resolve() not in allowed:
        raise ValueError(f"Source episode is not in the allowed {purpose} partition")
