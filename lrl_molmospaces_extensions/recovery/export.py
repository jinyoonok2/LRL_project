"""Publish validated recovery files with the H5 record committed last."""

from pathlib import Path
import os
import shutil
import tempfile

import h5py
import numpy as np


def attach_video_references(h5_path, folder, suffix):
    """The upstream memory-saving saver removes RGB keys before H5 export.

    Reconnect the videos it already wrote without retaining huge image tensors.
    """
    with h5py.File(h5_path, "a") as data:
        group = data["traj_0/obs"].require_group("sensor_data")
        for camera in ("head_camera", "wrist_camera_l", "wrist_camera_r"):
            name = f"episode_00000000_{camera}{suffix}.mp4"
            path = Path(folder) / name
            if not path.is_file():
                path = Path(folder) / "other_cameras" / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing exported recovery video: {name}")
            if camera in group:
                del group[camera]
            raw = name.encode()
            encoded = np.zeros(max(100, len(raw) + 1), dtype=np.uint8)
            encoded[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            group.create_dataset(camera, data=encoded)


def publish_recovery(folder, destination, h5_path):
    import decord
    folder, destination, h5_path = map(Path, (folder, destination, h5_path))
    with h5py.File(h5_path) as data:
        t = data["traj_0"]
        length = len(t["obs/agent/qpos"])
        if not data["valid_traj_mask"][:].all():
            raise ValueError("Only accepted recoveries may be published")
        for key in t["actions"]:
            if len(t["actions"][key]) != length:
                raise ValueError("Recovery action/observation length mismatch")
        for camera in ("head_camera", "wrist_camera_l", "wrist_camera_r"):
            name = t[f"obs/sensor_data/{camera}"][()].tobytes().decode().rstrip("\0")
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("External recovery video path")
            path = folder / name
            if not path.is_file():
                path = folder / "other_cameras" / Path(name).name
            video = decord.VideoReader(str(path), num_threads=1)
            if len(video) != length:
                raise ValueError(f"Recovery video alignment mismatch: {path}")
            video.get_batch([0, len(video) - 1])
    files = [p for p in folder.rglob("*.mp4")] + [h5_path]
    destination.mkdir(parents=True, exist_ok=True)
    relative = [p.relative_to(folder) for p in files]
    if any((destination / p).exists() or (destination / p).is_symlink() for p in relative):
        raise FileExistsError("Recovery output already exists")
    created = []
    with tempfile.TemporaryDirectory(prefix=".recovery_publish_", dir=destination) as temp:
        staging = Path(temp)
        for source, name in zip(files, relative):
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        try:
            # Exclusive links publish complete regular files. Video publication
            # precedes H5, so loaders cannot see a partly copied trajectory.
            for name in relative:
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(staging / name, target)
                created.append(target)
        except BaseException:
            for path in reversed(created):
                path.unlink()
            raise
    return destination / h5_path.name
