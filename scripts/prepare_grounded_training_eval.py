"""Prepare the corrected-recipe evaluation on exactly the previous 169 starts."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from run_house_training import PROJECT, load_config, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--record', type=Path, required=True)
    args = p.parse_args()
    if args.record.exists():
        raise FileExistsError(args.record)
    config = load_config(args.config)
    previous = PROJECT / 'results/house_training_eval/2026-10-29/benchmark/house_20k'
    selection = json.loads((previous / 'selection.json').read_text())
    old_selection = deepcopy(selection)
    raw = (previous / 'benchmark.json').read_bytes()
    target = args.record.resolve() / 'benchmark'
    target.mkdir(parents=True)
    (target / 'benchmark.json').write_bytes(raw)
    selection.update(checkpoint=str(Path(config['output']) / 'model/step20000'),
        model_label='house_grounded_20k',
        eval_config='lrl_molmospaces_extensions.configs.molmobot_eval:GroundedHouseNavDoorEvalConfig',
        inputs={'point_prompts': True, 'conditioning_image': True, 'head_camera_warp': True},
        scope='Corrected recipe versus previous reduced-input 20k recipe; multiple features and processor limits differ, not a point-only ablation.')
    selection.pop('checkpoint_config_sha256', None)
    write_json(target / 'selection.json', selection)
    write_json(args.record / 'protocol.json', {
        'episodes': 169, 'benchmark_sha256': hashlib.sha256(raw).hexdigest(),
        'old_selection': old_selection, 'new_selection': selection,
        'old_output': '/bigtemp/xna8aw/nav_door/eval/final/house/pretrained_vs_20k_20261029/house_20k',
        'new_output': '/bigtemp/xna8aw/nav_door/eval/final/house/grounded_20k_20261030',
        'old_full_evaluation_job': '6755533', 'training_run': config['run_name'],
        'comparison': 'Complete recipes on identical starts/horizons; old two-view/no-point/no-warp versus new four-image/point/warp/augmentation/eight-time training.',
        'notes': 'No existing model or evaluation artifacts are overwritten. Pilot uses first push and pull starts; no early stopping.'})


if __name__ == '__main__':
    main()
