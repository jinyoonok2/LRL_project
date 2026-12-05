"""GPU reset/render inspection for yaw candidates; does not run a learned policy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run_original_door_eval import write_json


def select_validation_indices(episodes, references, shard=None, num_shards=12, smoke=False):
    if smoke and shard is not None:
        raise ValueError('Choose smoke or a house shard')
    if smoke:
        sources = set()
        for direction in ('push', 'pull'):
            i = next(i for i, e in enumerate(episodes)
                     if e['language']['task_description'].lower().startswith(direction+' '))
            sources.add(references[i]['source_opening_index'])
        return [i for i, r in enumerate(references) if r['source_opening_index'] in sources]
    if shard is None:
        return list(range(len(episodes)))
    houses = sorted({e['house_index'] for e in episodes})
    if not 0 <= shard < num_shards or num_shards > len(houses):
        raise ValueError('Invalid house shard')
    assigned = set(houses[shard::num_shards])
    return [i for i, e in enumerate(episodes) if e['house_index'] in assigned]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--num-shards', type=int, default=12)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--allow-invalid-resets', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import mujoco
    from PIL import Image
    from lrl_molmospaces_extensions.configs.molmobot_eval import FinalTrajectoryDoorEvalConfig
    from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec
    from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler
    from molmo_spaces.utils.pose import pos_quat_to_pose_mat

    episodes = json.loads((args.candidates / 'shared/benchmark.json').read_text())
    references = json.loads((args.candidates / 'shared/references.json').read_text())
    indices = select_validation_indices(episodes, references, args.shard, args.num_shards, args.smoke)
    rows = []
    for index in indices:
        episode, ref = episodes[index], references[index]
        sampler = None
        row = {k: ref[k] for k in ('index', 'source_opening_index', 'yaw_offset_degrees', 'house')}
        try:
            cfg = FinalTrajectoryDoorEvalConfig()
            cfg.scene_dataset = episode['scene_dataset']
            cfg.data_split = episode['data_split']
            cfg.seed = 42
            sampler = JsonEvalTaskSampler(cfg, EpisodeSpec(**episode))
            task = sampler.sample_task(house_index=episode['house_index'])
            if task is None:
                raise ValueError('No task produced')
            env = sampler.env
            model, data = env.current_model, env.current_data
            robot = env.current_robot.robot_view
            expected = ref['initial_state']
            for name, qpos in expected['qpos'].items():
                actual = robot.get_move_group(name).joint_pos
                if not np.allclose(actual, qpos, atol=2e-4, rtol=0):
                    raise ValueError(f'Reset qpos mismatch: {name}')
            pose = expected['base_pose']
            if not np.allclose(robot.base.pose, pos_quat_to_pose_mat(pose[:3], pose[3:]), atol=2e-3, rtol=0):
                raise ValueError('Reset world base pose mismatch')
            angle = task.door_object.get_joint_position(task.door_object.get_hinge_joint_index())
            if not np.isclose(angle, expected['door_angle'], atol=2e-4, rtol=0):
                raise ValueError('Reset door angle mismatch')
            if not np.isfinite(data.qpos).all() or task.judge_success():
                raise ValueError('Nonfinite or already successful reset')
            root = int(model.body_rootid[int(robot.base.root_body_id)])
            robot_geoms = set(np.flatnonzero(model.body_rootid[model.geom_bodyid] == root).tolist())
            if root == 0 or not robot_geoms:
                raise ValueError('Cannot identify robot collision geometry')
            contacts = []
            for contact in data.contact[:data.ncon]:
                a, b = int(contact.geom1), int(contact.geom2)
                if (a in robot_geoms or b in robot_geoms) and contact.dist < -0.002:
                    contacts.append({'geom1': model.geom(a).name, 'geom2': model.geom(b).name,
                                     'distance_m': float(contact.dist)})
            image_path = args.output / f'start_{ref["index"]:03d}_head.png'
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(env.render_rgb_frame('head_camera')).save(image_path)
            row.update(status='reset_verified_review_required', head_image=str(image_path),
                penetrating_robot_contacts=contacts,
                note='Contacts include floor/self contacts; compare with zero yaw. No IK or reachability certificate.')
        except Exception as exc:
            row.update(status='error', error=f'{type(exc).__name__}: {exc}')
        finally:
            if sampler is not None and sampler.env is not None:
                sampler.env.close()
        rows.append(row)
        write_json(args.output / 'report.json', {'complete': len(rows) == len(indices),
            'candidate_total': len(episodes), 'expected_indices': indices,
            'shard': args.shard, 'smoke': args.smoke,
            'benchmark_sha256': hashlib.sha256((args.candidates / 'shared/benchmark.json').read_bytes()).hexdigest(),
            'rows': rows, 'policy_run': False, 'approved': False})
        print(json.dumps(row), flush=True)
    if not args.allow_invalid_resets and any(row['status'] == 'error' for row in rows):
        raise SystemExit('Some candidate resets failed; inspect report before evaluating')


if __name__ == '__main__':
    main()
