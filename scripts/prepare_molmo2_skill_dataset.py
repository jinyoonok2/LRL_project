"""Build two-skill image/chat references from existing expert trajectories."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import time
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from lrl_molmospaces_extensions.recovery.source import json_row

CAMERAS = ('head_camera', 'wrist_camera_l', 'wrist_camera_r')


def coarse_skill(phase):
    if phase in {'navigate', 'final_align'}:
        return 'navigate'
    if phase in {'done', 'door_opening:complete'}:
        return None
    if phase == 'door_opening' or phase.startswith('door_opening:'):
        return 'open'
    raise ValueError(f'Unknown recorded phase: {phase}')


def label_frames(phases, phase_map, success):
    inverse = {int(value): key for key, value in phase_map.items()}
    if len(inverse) != len(phase_map):
        raise ValueError('Ambiguous phase map')
    if len(phases) != len(success):
        raise ValueError('Phase/success frame mismatch')
    names, skills = [], []
    for code in phases:
        name = inverse.get(int(code))
        if name is None:
            raise ValueError(f'Unmapped phase code: {code}')
        skill = coarse_skill(name)
        names.append(name)
        # Simulator opening success can precede completion of the expert's
        # active skill (and occasionally occur during navigation). It must not
        # overwrite the recorded controller label.
        skills.append(skill)
    return names, skills


def sample_frames(skills, count):
    if count < 1:
        raise ValueError('Positive samples-per-skill required')
    selected = []
    for skill in ('navigate', 'open'):
        frames = np.flatnonzero(np.array(skills, dtype=object) == skill)
        if not len(frames):
            raise ValueError(f'Trajectory has no eligible {skill} frames')
        positions = np.rint(np.linspace(0, len(frames)-1, min(count, len(frames)))).astype(int)
        selected.extend(int(frames[i]) for i in positions)
    return sorted(set(selected))


def segments(skills):
    result = []
    start = 0
    for i in range(1, len(skills)+1):
        if i == len(skills) or skills[i] != skills[start]:
            result.append({'start_frame': start, 'stop_frame_exclusive': i,
                           'skill': skills[start], 'excluded': skills[start] is None})
            start = i
    return result


def partitions(root):
    policies = {}
    for policy in ('house', 'trajectory'):
        membership = {}
        for split in ('train', 'val'):
            folder = root / policy / split
            index = folder / 'valid_trajectory_index.json'
            if index.exists():
                entries = [(folder / path, key) for house in json.loads(index.read_text()).values()
                           for path, trajectories in house.items() for key in trajectories]
            else:
                entries = []
                for path in sorted(folder.glob('house_*/*.h5')):
                    with h5py.File(path) as data:
                        keys = sorted(k for k in data if k.startswith('traj_'))
                        mask = np.asarray(data['valid_traj_mask']).reshape(-1) if 'valid_traj_mask' in data else np.ones(len(keys), bool)
                        if len(mask) != len(keys):
                            raise ValueError(f'Invalid trajectory mask: {path}')
                        entries.extend((path, key) for key, keep in zip(keys, mask) if keep)
            for path, key in entries:
                identity = (path.resolve(), key)
                if identity in membership:
                    raise ValueError(f'Duplicate or overlapping {policy} partition: {identity}')
                membership[identity] = split
        policies[policy] = membership
    if set(policies['house']) != set(policies['trajectory']):
        raise ValueError('House and trajectory policies cover different trajectories')
    return policies


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def prepare_trajectory(identity, splits, output, count, max_image_size, resume):
    import decord
    from PIL import Image
    samples = []
    path, key = identity
    uid = hashlib.sha256(f'{path}:{key}'.encode()).hexdigest()[:16]
    with h5py.File(path) as data:
        trajectory = data[key]
        success = np.asarray(trajectory['success'], dtype=bool).reshape(-1)
        scene = json_row(trajectory['obs_scene'], ())
        phases = np.asarray(trajectory['obs/extra/policy_phase']).reshape(-1)
        names, skills = label_frames(phases, scene['policy_phases'], success)
        chosen = sample_frames(skills, count)
        goal = scene.get('task_description')
        if not goal:
            raise ValueError(f'Missing recorded task instruction: {path}')
        dt = float(scene['policy_dt_ms']) / 1000
        videos = {}
        images = {frame: [] for frame in chosen}
        for camera in CAMERAS:
            raw = trajectory[f'obs/sensor_data/{camera}'][()].tobytes().decode().rstrip('\0')
            relative = Path(raw)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Unsafe source video reference: {raw}')
            video_path = path.parent / relative
            if not video_path.exists():
                video_path = path.parent/'other_cameras'/relative.name
            reader = decord.VideoReader(str(video_path), num_threads=1)
            if len(reader) != len(success):
                raise ValueError(f'Video/H5 alignment mismatch: {video_path}')
            videos[camera] = str(video_path.resolve())
            image_paths = [Path('images')/uid/f'frame_{frame:06d}_{camera}.jpg' for frame in chosen]
            cached = resume and all((output/p).is_file() for p in image_paths)
            if cached:
                for p in image_paths:
                    with Image.open(output/p) as image:
                        image.load()
            else:
                frames = reader.get_batch(chosen).asnumpy()
                for image_path, pixels in zip(image_paths, frames):
                    destination = output/image_path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    image = Image.fromarray(pixels)
                    image.thumbnail((max_image_size,max_image_size))
                    image.save(destination, quality=90)
            for frame, image_path in zip(chosen, image_paths):
                images[frame].append(str(image_path))
            del reader
        info = {'trajectory_id': uid, 'source_h5': str(path), 'traj_key': key,
                'splits': splits, 'frames': len(success), 'policy_dt_s': dt,
                'recorded_phase_counts': dict(Counter(names)), 'segments': segments(skills),
                'selected_frames': chosen, 'source_videos': videos,
                'first_simulator_success_frame': int(np.flatnonzero(success)[0]) if success.any() else None,
                'review_flags': ['simulator_success_during_navigation'] if any(
                    bool(flag) and skill=='navigate' for flag,skill in zip(success,skills)) else []}
        for frame in chosen:
            answer = {'skill': skills[frame], 'target': 'door'}
            prompt = ('Choose the skill to execute now for this goal: '+goal+
                '\nImages are head camera, left wrist, and right wrist, in that order. '
                'Available skills: navigate (including approach/alignment), open (including grasp and door manipulation). '
                'Return only JSON with skill and target keys; target is door.')
            samples.append({'id':f'{uid}_{frame:06d}', 'trajectory_id':uid,
                'source_h5':str(path), 'traj_key':key, 'frame':frame, 'time_s':round(frame*dt,6),
                'splits':splits, 'recorded_phase':names[frame], 'skill':skills[frame], 'target':'door',
                'review_status':'unreviewed', 'label_basis':'recorded_expert_phase',
                'simulator_success':bool(success[frame]), 'review_flags':info['review_flags'],
                'images':images[frame], 'messages':[
                    {'role':'user', 'content':[{'type':'image','image':p} for p in images[frame]]+[{'type':'text','text':prompt}]},
                    {'role':'assistant','content':[{'type':'text','text':json.dumps(answer)}]}]})
    return info, samples


def build(root, output, count=3, max_image_size=768, workers=1, resume=False):
    import decord
    from PIL import Image

    previous = None
    if output.exists():
        if not resume:
            raise FileExistsError(f'Choose a new dataset output: {output}')
        previous = json.loads((output/'manifest.json').read_text())
        if (previous['status'] != 'building' or previous['source'] != str(root.resolve())
                or previous['samples_per_skill'] != count or previous['max_image_size'] != max_image_size
                or previous['cameras'] != list(CAMERAS)):
            raise ValueError('Resume requires an unfinished dataset with matching source and settings')
        started = previous.get('build_started_at_ns', (output/'manifest.json').stat().st_mtime_ns)
        if any(p.stat().st_mtime_ns > started for p in root.glob('house/*/house_*/*') if p.is_file()):
            raise ValueError('Source files changed after the dataset build began')
    else:
        started = time.time_ns()
    policies = partitions(root)
    output.mkdir(parents=True, exist_ok=resume)
    manifest = {'status': 'building', 'source': str(root.resolve()), 'skills': ['navigate','open'],
        'alignment_mapping': 'final_align -> navigate', 'label_status': 'automatic_unreviewed',
        'label_basis': 'Recorded expert phase; not certified physical handoff readiness',
        'samples_per_skill': count, 'cameras': list(CAMERAS), 'max_image_size': max_image_size,
        'source_h5_and_videos_modified': False, 'build_started_at_ns': started, 'workers': workers, 'trajectories': []}
    manifest['chat_format']='typed_multimodal_content'
    write_json(output/'manifest.json', manifest)
    samples = []
    raw_counts = Counter()
    ordered = sorted(policies['house'], key=lambda x:(str(x[0]), x[1]))
    jobs = [(identity, {policy:mapping[identity] for policy,mapping in policies.items()},
             output, count, max_image_size, resume) for identity in ordered]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for number, (info, rows) in enumerate(executor.map(lambda job: prepare_trajectory(*job), jobs)):
            manifest['trajectories'].append(info)
            raw_counts.update(info['recorded_phase_counts'])
            samples.extend(rows)
            if (number+1)%25 == 0:
                print(f'Prepared {number+1}/{len(ordered)} trajectories',flush=True)
    counts = {}
    for policy in ('house','trajectory'):
        counts[policy] = {}
        for split in ('train','val'):
            selected = [r for r in samples if r['splits'][policy]==split]
            folder = output/policy/split
            folder.mkdir(parents=True, exist_ok=resume)
            with (folder/'samples.jsonl').open('w') as stream:
                for row in selected:
                    stream.write(json.dumps(row)+'\n')
            counts[policy][split] = {'trajectories':sum(v==split for v in policies[policy].values()),
                'samples':len(selected), 'skills':dict(Counter(r['skill'] for r in selected))}
    manifest.update(status='complete', total_trajectories=len(policies['house']),
        total_samples=len(samples), image_count=sum(len(r['images']) for r in samples),
        recorded_phase_counts=dict(raw_counts), split_counts=counts,
        flagged_trajectories=[{'trajectory_id':t['trajectory_id'],'source_h5':t['source_h5'],
                              'review_flags':t['review_flags']} for t in manifest['trajectories'] if t['review_flags']],
        excluded_frames=sum(s['stop_frame_exclusive']-s['start_frame'] for t in manifest['trajectories']
                            for s in t['segments'] if s['excluded']))
    write_json(output/'manifest.json',manifest)
    (output/'README.md').write_text(
        '# Molmo2 navigation/opening phase references\n\n'
        f'{manifest["total_trajectories"]} existing expert trajectories; {len(samples)} image/chat examples. '
        'This is a derived skill-selection dataset, not newly generated robot motion.\n\n'
        'Targets are `navigate` and `open`. Recorded `final_align` frames are merged into navigation. '
        'Opening includes its internal approach, grasp and manipulation phases. '
        'Recorded done/complete phases are excluded. Simulator opening success may precede '
        'expert skill completion; it is retained as metadata, not used to replace skill labels. '
        'No trajectories were dropped.\n\n'
        f'Up to {count} frames per skill are sampled deterministically, including the first and last eligible frames. '
        'Each example has synchronized head, left-wrist and right-wrist JPEGs. '
        'The manifest also records contiguous frame segments for generating denser samples later.\n\n'
        'Layout: `images/` stores images once; `house/{train,val}/samples.jsonl` and '
        '`trajectory/{train,val}/samples.jsonl` reference those same images. '
        'The two split policies are separate experiments: use one policy consistently. '
        'Trajectory splits can share houses; house splits hold out houses.\n\n'
        'JSONL rows contain a user image/instruction message and an assistant JSON response '
        '`{"skill":"navigate","target":"door"}` or `{"skill":"open","target":"door"}`. '
        'Resolve relative image paths against this dataset root before calling the Molmo2 processor. '
        'Source H5 paths, frames, recorded phases and split membership are provenance metadata; '
        'do not add label metadata to the model input. Original H5s/videos are unchanged.\n\n'
        'All labels are automatic and unreviewed references from expert phase records. '
        'Review transition examples before treating them as certified switching decisions or fine-tuning targets. '
        'This version contains successful expert demonstrations only, with no failure/recovery/stop labels '
        'and no wheel/joint action targets. It does not validate physical readiness for handoff.\n\n'
        'See `manifest.json` for exact split/sample counts, phase mappings and original videos.\n')
    print(json.dumps({k:manifest[k] for k in ['status','total_trajectories','total_samples','image_count','split_counts']},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/final'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples-per-skill', type=int, default=3)
    parser.add_argument('--max-image-size', type=int, default=768)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.samples_per_skill,args.max_image_size,args.workers) < 1:
        parser.error('Positive sample count and image size required')
    build(args.source.resolve(), args.output.resolve(), args.samples_per_skill, args.max_image_size, args.workers, args.resume)


if __name__ == '__main__':
    main()
