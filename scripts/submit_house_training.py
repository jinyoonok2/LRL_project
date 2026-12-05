"""Submit preparation, a GPU preflight, and resumable training stages."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

import yaml

from run_house_training import PROJECT, load_config, write_json


def requests(config, snapshot):
    resources = config['resources']
    base = ['sbatch', '--parsable', '--account=' + resources['account'],
        '--chdir=' + str(PROJECT), '--output=slurm_logs/%x-%j.out', '--error=slurm_logs/%x-%j.err']
    script = 'scripts/sbatch_house_training.sh'
    prefix = config.get('job_prefix', 'nav-house-20k')
    prepare = base + ['--job-name=' + prefix + '-prepare', '--partition=cpu',
        '--cpus-per-task=' + str(resources['prepare_cpus']), '--mem=' + resources['prepare_memory'],
        '--time=' + resources['prepare_time'], script, '--config', str(snapshot), '--stage', 'prepare']
    gpu = ['--partition=gpu', '--gres=gpu:1', '--constraint=' + resources['gpu_constraint'],
        '--cpus-per-task=' + str(resources['train_cpus']), '--mem=' + resources['train_memory']]
    preflight = base + gpu + ['--job-name=' + prefix + '-preflight', '--time=' + resources['preflight_time'],
        script, '--config', str(snapshot), '--stage', 'preflight']
    stages = [base + gpu + [f'--job-name={prefix}-to{target}', '--time=' + resources['train_time'],
        script, '--config', str(snapshot), '--stage', 'train', '--target', str(target)]
        for target in config['training']['stage_targets']]
    return [('prepare', prepare), ('preflight', preflight), *[(str(t), cmd) for t, cmd in zip(config['training']['stage_targets'], stages)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    record = PROJECT / 'results/training' / config['run_name']
    snapshot = record / 'recipe.yaml'
    plan = requests(config, snapshot)
    if not args.submit:
        print(json.dumps({'record': str(record), 'output': config['output'], 'requests': plan}, indent=2))
        return
    output = Path(config['output'])
    if record.exists() or output.exists():
        raise FileExistsError('A run already exists; inspect before creating another submission')
    if not (Path(config['initial_checkpoint']) / 'config.yaml').is_file():
        raise FileNotFoundError('Original pretrained checkpoint is missing')
    record.mkdir(parents=True)
    output.mkdir(parents=True)
    (record / 'runs').symlink_to(output)
    snapshot.write_text(yaml.safe_dump(config, sort_keys=False))
    (output / 'recipe.yaml').write_text(snapshot.read_text())
    (PROJECT / 'slurm_logs').mkdir(exist_ok=True)
    report = {'submitted_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'recipe': config,
        'jobs': [], 'source_sha256': {str(path): hashlib.sha256((PROJECT / path).read_bytes()).hexdigest()
        for path in ['scripts/run_house_training.py', 'scripts/submit_house_training.py',
            'scripts/sbatch_house_training.sh', 'lrl_molmospaces_extensions/dataset/prepare_training.py']}}
    if config['training'].get('input_audit'):
        for name in ('scripts/train_house_molmobot.py', 'lrl_molmospaces_extensions/training/inputs.py',
                     'lrl_molmospaces_extensions/training/resume.py'):
            report['source_sha256'][name] = hashlib.sha256((PROJECT / name).read_bytes()).hexdigest()
    previous = None
    for stage, command in plan:
        submitted = command.copy()
        if previous:
            submitted[1:1] = ['--dependency=afterok:' + previous, '--kill-on-invalid-dep=yes']
        job = subprocess.check_output(submitted, cwd=PROJECT, text=True).strip().split(';')[0]
        report['jobs'].append({'stage': stage, 'job_id': job, 'dependency': previous, 'command': submitted})
        previous = job
        write_json(record / 'submission.json', report)
        print(f'{stage}: {job}', flush=True)
    print(f'Record: {record}', flush=True)


if __name__ == '__main__':
    main()
