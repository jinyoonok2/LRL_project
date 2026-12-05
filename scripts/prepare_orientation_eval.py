"""Prepare paired opening yaw candidates; simulator validity is checked separately."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random

from run_original_door_eval import PROJECT, write_json

OFFSETS = (0, -10, 10, -20, 20)


def choose_starts(episodes, seed=42):
    """One start per validation house, balanced six push/six pull, before outcomes."""
    houses = sorted({e['house_index'] for e in episodes})
    if len(houses) != 12:
        raise ValueError('Expected all 12 validation houses')
    rng = random.Random(seed)
    options = {}
    for house in houses:
        options[house] = [i for i, e in enumerate(episodes) if e['house_index'] == house]
        rng.shuffle(options[house])
        by_direction = {}
        for i in options[house]:
            direction = episodes[i]['language']['task_description'].split()[0].lower()
            by_direction.setdefault(direction, i)
        options[house] = list(by_direction.values())

    def search(k, chosen, pushes):
        if pushes > 6 or len(chosen) - pushes > 6:
            return None
        if k == len(houses):
            return chosen
        for i in options[houses[k]]:
            text = episodes[i]['language']['task_description'].lower()
            if text.startswith('push '):
                push = 1
            elif text.startswith('pull '):
                push = 0
            else:
                raise ValueError('Expected atomic push/pull opening instructions')
            result = search(k + 1, chosen + [i], pushes + push)
            if result is not None:
                return result
        return None

    chosen = search(0, [], 0)
    if chosen is None:
        raise ValueError('Cannot balance directions across houses')
    return chosen


def rotate_start(episode, reference, degrees):
    episode, reference = deepcopy(episode), deepcopy(reference)
    base = episode['robot']['init_qpos']['base']
    pose = episode['task']['robot_base_pose']
    if len(base) != 3 or len(pose) != 7:
        raise ValueError('Expected RB-Y1 holonomic base and xyz+wxyz world pose')
    w, x, y, z = pose[3:]
    if abs(x) > 1e-5 or abs(y) > 1e-5 or not math.isclose(w*w + z*z, 1, abs_tol=1e-5):
        raise ValueError('Expected normalized planar base orientation')
    yaw = 2 * math.atan2(z, w)
    if abs(math.atan2(math.sin(yaw-base[2]), math.cos(yaw-base[2]))) > 1e-4:
        raise ValueError('World orientation and base joint yaw disagree')
    if any(abs(base[i] - pose[i]) > 1e-4 for i in (0, 1)):
        raise ValueError('World and joint base positions disagree')
    if degrees:
        delta = math.radians(degrees)
        c, s = math.cos(delta/2), math.sin(delta/2)
        pose[3:] = [c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w]
        base[2] = math.atan2(math.sin(base[2]+delta), math.cos(base[2]+delta))
    reference['initial_state']['base_pose'] = deepcopy(pose)
    reference['initial_state']['qpos'] = deepcopy(episode['robot']['init_qpos'])
    return episode, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--all-starts', action='store_true', help='Use all 168 eligible opening starts')
    parser.add_argument('--model-pair', choices=('previous', 'corrected'), default='previous')
    parser.add_argument('--action-seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--source-benchmark', type=Path,
                        default=PROJECT / 'results/benchmarks/house_opening')
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError(root)
    if len(args.action_seeds) != len(set(args.action_seeds)) or any(s < 0 for s in args.action_seeds):
        raise ValueError('Use distinct nonnegative action-sampling seeds')
    source = args.source_benchmark.resolve()
    episodes = json.loads((source / 'benchmark.json').read_text())
    refs = {r['index']: r for r in json.loads((source / 'references.json').read_text())}
    manifest = json.loads((PROJECT / 'results/final/house/split_manifest.json').read_text())
    if args.all_starts and len(episodes) != 168:
        raise ValueError('Expected all 168 eligible opening starts')
    chosen = list(range(len(episodes))) if args.all_starts else choose_starts(episodes)
    assert set(episodes[i]['house_index'] for i in chosen).isdisjoint(manifest['houses']['train'])
    candidates, references = [], []
    for source_index in chosen:
        for offset in OFFSETS:
            episode, reference = rotate_start(episodes[source_index], refs[source_index], offset)
            reference.update(index=len(candidates), source_opening_index=source_index,
                             yaw_offset_degrees=offset)
            episode['seed'] = 42
            candidates.append(episode)
            references.append(reference)
    common = root / 'shared'
    write_json(common / 'benchmark.json', candidates)
    write_json(common / 'references.json', references)
    corrected = args.model_pair == 'corrected'
    models = {
        'pretrained': PROJECT.parent / 'hf_models/MolmoBot-RBY1Multitask',
        ('house_grounded_20k' if corrected else 'house_20k'): Path('/bigtemp/xna8aw/nav_door/train/final/house') /
            ('grounded_20k_gb4_20261030' if corrected else 'llm_20k_gb4_20261021') / 'model/step20000',
    }
    cases = {label if len(args.action_seeds) == 1 else f'{label}_seed{seed}': (label, checkpoint, seed)
             for label, checkpoint in models.items() for seed in args.action_seeds}
    for label, (base_model, checkpoint, action_seed) in cases.items():
        target = root / label
        target.mkdir(parents=True)
        (target / 'benchmark.json').symlink_to('../shared/benchmark.json')
        write_json(target / 'selection.json', {
            'count': len(candidates), 'seed': 42, 'upstream_indices': [r['source_opening_index'] for r in references],
            'checkpoint': str(checkpoint.resolve()), 'model_label': label,
            'base_model': base_model, 'action_sampling_seed': action_seed,
            'requires_validity_review': True,
            'eval_config': ('olmo.eval.configure_molmo_spaces:MolmoBotRBY1DoorPlusOpenEvalConfig' if corrected else
                'lrl_molmospaces_extensions.configs.molmobot_eval:FinalTrajectoryDoorEvalConfig'),
            'horizon': 1000, 'terminate_upon_success': False, 'min_grasp_frames': 30,
            'grasp_signal': 'target_handle', 'verify_reference_initial_state': True,
            'references': str((common / 'references.json').resolve()),
            'inputs': {'point_prompts': corrected, 'conditioning_image': corrected, 'head_camera_warp': corrected},
            'scope': 'Opening after expert navigation, yaw robustness; candidate states require simulator validity review before policy evaluation.',
        })
    write_json(root / 'protocol.json', {
        'source_benchmark': str(source), 'source_sha256': hashlib.sha256((source/'benchmark.json').read_bytes()).hexdigest(),
        'source_opening_indices': chosen, 'starts': len(chosen), 'houses': len({episodes[i]['house_index'] for i in chosen}),
        'push': sum(episodes[i]['language']['task_description'].lower().startswith('push ') for i in chosen),
        'pull': sum(episodes[i]['language']['task_description'].lower().startswith('pull ') for i in chosen),
        'models': list(cases), 'model_pair': args.model_pair,
        'action_seeds': args.action_seeds, 'physics_seed': 42,
        'checkpoints': len(models), 'total_planned_rollouts': len(candidates) * len(cases),
        'offsets_degrees': OFFSETS, 'candidates_per_model': len(candidates),
        'status': 'prepared_candidates_not_simulator_validated_not_submitted',
        'initialization': 'Rotate entire robot around its world base center. Preserve position, non-base joint pose, target door angle and scene; reset velocities/integration state as in source evaluation.',
        'validity_rule': 'Review simulator reset checks, collision contacts and head images before running either model. Freeze one shared eligible-index mask before policy outcomes; retain zero references and report all exclusions.',
        'primary_metrics': ['opening success', '30 cumulative handle contact frames through first opening success', 'paired change versus zero yaw'],
        'scope': ('Full 168-start grid' if args.all_starts else '12-start pilot') + '; no training data export or jobs submitted.',
    })
    print(f'Prepared {len(chosen)} starts, {len(candidates)} yaw candidates per model; simulator validation pending.')


if __name__ == '__main__':
    main()
