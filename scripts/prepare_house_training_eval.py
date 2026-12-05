"""Prepare matched full-navigation house validation for pretrained and 20k models."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from prepare_final_nav_eval import prepare
from run_original_door_eval import PROJECT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError(root)
    common = root / 'shared'
    prepare(common, split='house')
    episodes = json.loads((common / 'benchmark.json').read_text())
    assert len({e['house_index'] for e in episodes}) == 12
    # Make both directions part of each two-episode pilot; retain all episodes.
    first = [next(i for i, e in enumerate(episodes) if re.search(r'\b' + direction + r'\b',
        e['language']['task_description'].lower())) for direction in ('push', 'pull')]
    order = first + [i for i in range(len(episodes)) if i not in first]
    episodes = [episodes[i] for i in order]
    training = Path('/bigtemp/xna8aw/nav_door/train/final/house/llm_20k_gb4_20261021')
    assert json.loads((training / 'stages/20000.json').read_text())['completed_updates'] == 20000
    for label, checkpoint in {
        'pretrained': PROJECT.parent / 'hf_models/MolmoBot-RBY1Multitask',
        'house_20k': training / 'model/step20000',
    }.items():
        if not (checkpoint / 'config.yaml').is_file():
            raise FileNotFoundError(checkpoint)
        target = root / label
        write_json(target / 'benchmark.json', episodes)
        write_json(target / 'selection.json', {
            'count': len(episodes), 'seed': 42, 'upstream_indices': order,
            'source_partition': 'house validation', 'houses': 12,
            'checkpoint': str(checkpoint.resolve()), 'model_label': label,
            'checkpoint_config_sha256': hashlib.sha256((checkpoint / 'config.yaml').read_bytes()).hexdigest(),
            'eval_config': 'lrl_molmospaces_extensions.configs.molmobot_eval:FinalTrajectoryNavDoorEvalConfig',
            'horizon': 2000, 'episode_horizons': {str(i): max(2000, 2 * e['source']['episode_length'])
                for i, e in enumerate(episodes)},
            'terminate_upon_success': False, 'min_grasp_frames': 30,
            'grasp_signal': 'target_handle',
            'inputs': {'point_prompts': False, 'conditioning_image': False, 'head_camera_warp': False},
            'scope': 'Full navigation and opening from recorded house-validation navigation starts; matching reduced inputs. No expert navigation or action replay.',
            'initialization': 'Recorded scene/configuration starts, not exact full-physics replay.',
            'benchmark_sha256': hashlib.sha256((target / 'benchmark.json').read_bytes()).hexdigest(),
        })
    write_json(root / 'protocol.json', {'models': ['pretrained', 'house_20k'],
        'episodes_per_model': len(episodes), 'pilot_indices': [0, 1],
        'pilot_directions': ['push', 'pull'], 'original_order': order,
        'stopping': 'Full horizon, no early success termination; same episode horizons for both models.',
        'primary_metrics': ['any opening success', 'opening with 30 cumulative target-handle contact frames through first success'],
        'secondary_metric': '30 cumulative target-handle contact frames over the full rollout',
        'training_config': str(PROJECT / 'configs/nav_door_house_llm_20k.yaml')})


if __name__ == '__main__':
    main()
