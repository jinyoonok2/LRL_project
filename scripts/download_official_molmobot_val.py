"""Install published MolmoBot door-opening validation, without training data.

Usage: python download_official_molmobot_val.py /path/to/molmobot_official
Only package indexes and validation shards are downloaded. Shards are verified
against Hugging Face LFS SHA256 hashes, extracted with tar's data filter, then
removed. A pinned revision and per-task manifests make the installation auditable.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile

import h5py
import pyarrow.parquet as pq
import requests
import zstandard

REPO = "allenai/molmobot-data"
CONFIG = "DoorOpeningDataGenConfig"
API = f"https://huggingface.co/api/datasets/{REPO}"


def get(url, **kwargs):
    response = requests.get(url, timeout=(30, 180), **kwargs)
    response.raise_for_status()
    return response


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def install_task(root, revision, config):
    marker = root / "metadata" / f"{config}.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["revision"] != revision:
            raise ValueError(f"Revision differs for {config}")
        return saved
    listing = get(f"{API}/tree/{revision}/{config}").json()
    indexes = [x["path"] for x in listing
               if x["path"].split("/")[-1].startswith("val_pkgs-")
               and x["path"].endswith(".parquet")]
    if not indexes:
        return None  # The additional ObjectBackfill task has no validation split.
    entries = []
    for index in indexes:
        payload = get(f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{index}").content
        (root / "metadata" / Path(index).name.replace("val_pkgs", config + "_val_pkgs")).write_bytes(payload)
        entries.extend(pq.read_table(io.BytesIO(payload)).to_pylist())
    indexed = {(e["shard_id"], e["path"]): e for e in entries}
    if len(indexed) != len(entries):
        raise ValueError(f"Duplicate package names in {config}")
    task = root / "val" / config
    task.mkdir(parents=True, exist_ok=True)
    extracted = set()
    for shard in sorted({e["shard_id"] for e in entries}):
        remote = f"{config}/val_shards/{shard:05d}.tar"
        nodes = get(f"{API}/tree/{revision}/{config}/val_shards").json()
        info = next(x for x in nodes if x["path"] == remote)
        archive = root / ".downloads" / f"{config}_{shard:05d}.tar"
        print(f"Downloading {remote}: {info['size'] / 1e9:.2f} GB", flush=True)
        digest = hashlib.sha256()
        with get(f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{remote}", stream=True) as response:
            with archive.open("wb") as output:
                for chunk in response.iter_content(8 * 1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
        if archive.stat().st_size != info["size"] or digest.hexdigest() != info["lfs"]["oid"]:
            raise ValueError(f"Shard size/SHA256 mismatch: {remote}")
        with tarfile.open(archive) as outer:
            for member in outer:
                identity = (shard, member.name)
                if not member.isfile() or identity not in indexed:
                    continue
                entry = indexed[identity]
                if member.size != entry["size"] or entry["shard_id"] != shard:
                    raise ValueError(f"Package index mismatch: {member.name}")
                destination = task / f"part{entry['part']}"
                destination.mkdir(exist_ok=True)
                with outer.extractfile(member) as compressed:
                    with zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
                        with tarfile.open(fileobj=reader, mode="r|") as inner:
                            inner.extractall(destination, filter="data")
                extracted.add(identity)
        archive.unlink()
    if extracted != set(indexed):
        raise ValueError(f"Missing packages for {config}: {set(indexed) - extracted}")
    trajectories = 0
    h5s = sorted(task.rglob("*.h5"))
    for path in h5s:
        with h5py.File(path, "r") as data:
            trajectories += sum(k.startswith("traj_") for k in data)
    result = {"config": config, "revision": revision, "split": "val",
              "packages": len(entries), "compressed_bytes": sum(e["size"] for e in entries),
              "inflated_bytes": sum(e["inflated_size"] for e in entries),
              "h5_files": len(h5s), "trajectories": trajectories,
              "mp4_files": sum(1 for _ in task.rglob("*.mp4")),
              "shard_sha256_verified": True}
    write_json(marker, result)
    print(f"Verified {config}: {trajectories} trajectories", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    for directory in [root, root / "train", root / "val", root / "metadata", root / ".downloads"]:
        directory.mkdir(parents=True, exist_ok=True)
    if any((root / "train").iterdir()):
        raise ValueError("Training directory must remain empty")
    source_file = root / "metadata" / "source.json"
    if source_file.exists():
        source = json.loads(source_file.read_text())
    else:
        source = {"repo": REPO, "revision": get(API).json()["sha"],
                  "created_utc": datetime.now(timezone.utc).isoformat()}
        write_json(source_file, source)
    revision = source["revision"]
    unexpected = [p.name for p in (root / "val").iterdir() if p.name != CONFIG]
    if unexpected:
        raise ValueError(f"Unexpected tasks in door-only installation: {unexpected}")
    results = [install_task(root, revision, CONFIG)]
    if results[0] is None:
        raise ValueError("Door-opening validation index is missing")
    write_json(root / "metadata" / "validation_manifest.json",
               {**source, "complete": True, "training_downloaded": False, "tasks": results,
                "compressed_bytes": sum(r["compressed_bytes"] for r in results),
                "inflated_bytes": sum(r["inflated_bytes"] for r in results)})
    shutil.rmtree(root / ".downloads")
    for path in root.rglob("*"):
        if not path.is_symlink():
            path.chmod(0o2770 if path.is_dir() else 0o660)
    root.chmod(0o2770)
    print("Door-opening validation verified; train/ is empty.", flush=True)


if __name__ == "__main__":
    main()
