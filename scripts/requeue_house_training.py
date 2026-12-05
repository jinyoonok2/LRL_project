"""Resume the retained house-training milestones after a failed continuation."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

from run_house_training import PROJECT, load_config, write_json
from submit_house_training import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(config['output'])
    record = PROJECT / 'results/training' / config['run_name']
    snapshot = record / 'recipe.yaml'
    if load_config(snapshot) != config:
        raise ValueError('Recovery recipe must match the original run')
    completed = sorted(int(f.stem) for f in (output / 'stages').glob('*.json'))
    if not completed:
        raise ValueError('No verified completed milestone; inspect preparation and preflight first')
    base = completed[-1]
    checkpoint = output / 'model' / f'step{base}'
    if not (checkpoint / 'model_and_optim/.metadata').is_file() or not (checkpoint / 'train/rank0.pt').is_file():
        raise ValueError('Verified milestone checkpoint is incomplete')
    later = [p for p in (output / 'model').glob('step*') if p.name[4:].isdigit() and int(p.name[4:]) > base]
    if later:
        raise ValueError('A newer checkpoint needs inspection before selecting a recovery start')
    remaining = [t for t in config['training']['stage_targets'] if t > base]
    if not remaining:
        raise ValueError('The full update budget is already complete')
    all_requests = requests(config, snapshot)
    pilot = all_requests[1][1].copy()
    pilot[pilot.index('--stage') + 1] = 'resume-preflight'
    pilot += ['--target', str(base + 10)]
    for i, value in enumerate(pilot):
        if value.startswith('--job-name='):
            pilot[i] = '--job-name=nav-house-20k-resume-check'
    plan = [('resume_preflight', pilot)] + [(stage, command) for stage, command in all_requests if stage.isdigit() and int(stage) in remaining]
    if not args.submit:
        print(json.dumps({'resume_step': base, 'requests': plan}, indent=2))
        return
    current = json.loads((record / 'submission.json').read_text())
    if current.get('active_recovery'):
        raise ValueError('Recovery is already recorded; inspect its jobs before resubmitting')
    report = {'submitted_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'resume_step': base, 'checkpoint': str(checkpoint), 'optimizer_reset': False, 'jobs': [],
        'reason': 'Adam placeholders for unused language output parameters requested absent checkpoint keys',
        'source_sha256': {name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() for name in [
            'scripts/run_house_training.py', 'scripts/train_house_molmobot.py',
            'lrl_molmospaces_extensions/training/resume.py', 'scripts/requeue_house_training.py']}}
    report_path = record / 'recovery_20261027.json'
    if report_path.exists():
        raise FileExistsError(report_path)
    previous = None
    for stage, command in plan:
        cmd = command.copy()
        if previous:
            cmd[1:1] = ['--dependency=afterok:' + previous, '--kill-on-invalid-dep=yes']
        job = subprocess.check_output(cmd, cwd=PROJECT, text=True).strip().split(';')[0]
        report['jobs'].append({'stage': stage, 'job_id': job, 'dependency': previous, 'command': cmd})
        write_json(report_path, report)
        # Publish immediately, so an interrupted submission cannot cause duplicates.
        current['active_recovery'] = str(report_path)
        current['current_jobs'] = report['jobs']
        write_json(record / 'submission.json', current)
        previous = job
        print(f'{stage}: {job}', flush=True)


if __name__ == '__main__':
    main()
