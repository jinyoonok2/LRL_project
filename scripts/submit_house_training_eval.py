"""Queue two matched house-validation pilots, then success-gated full arrays."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

from run_original_door_eval import PROJECT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    record, output = args.record.resolve(), args.output.resolve()
    if (record / 'submission.json').exists() or output.exists():
        raise FileExistsError('An evaluation submission/output already exists; inspect before retry')
    protocols = {label: json.loads((record / 'benchmark' / label / 'selection.json').read_text())
                 for label in ('pretrained', 'house_20k')}
    assert protocols['pretrained']['benchmark_sha256'] == protocols['house_20k']['benchmark_sha256']
    assert all(s['count'] == 169 for s in protocols.values())
    base = ['sbatch', '--parsable', '--account=xna8aw_base', '--partition=gpu',
        '--gres=gpu:1', '--constraint=h100_94gb', '--cpus-per-task=8', '--mem=96G',
        '--chdir=' + str(PROJECT), '--output=slurm_logs/%x-%A_%a.out',
        '--error=slurm_logs/%x-%A_%a.err']
    requests = []
    for stage in ('pilot', 'full'):
        for label in protocols:
            benchmark = record / 'benchmark' / label
            command = base + [f'--job-name=house-eval-{label}-{stage}',
                '--array=0' if stage == 'pilot' else '--array=0-16%1',
                '--time=03:00:00' if stage == 'pilot' else '--time=12:00:00',
                '--export=ALL,ORIGINAL_DOOR_BENCHMARK=' + str(benchmark)
                + ',ORIGINAL_DOOR_OUTPUT=' + str(output / label)
                + ',ORIGINAL_DOOR_SHARD_SIZE=' + ('2' if stage == 'pilot' else '10'),
                'scripts/sbatch_original_door_eval.sh']
            requests.append((stage, label, command))
    if not args.submit:
        print(json.dumps(requests, indent=2))
        return
    report = {'submitted_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'output': str(output), 'jobs': [], 'protocol': str(record / 'benchmark/protocol.json'),
        'note': 'Both pilots must pass before either full array starts. Full shard zero reuses pilot episodes.',
        'source_sha256': {name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() for name in (
            'scripts/run_original_door_eval.py', 'scripts/prepare_final_nav_eval.py',
            'scripts/prepare_house_training_eval.py', 'scripts/sbatch_original_door_eval.sh',
            'lrl_molmospaces_extensions/configs/molmobot_eval.py')}}
    pilots = []
    for stage, label, command in requests:
        if stage == 'full':
            command[1:1] = ['--dependency=afterok:' + ':'.join(pilots), '--kill-on-invalid-dep=yes']
        job = subprocess.check_output(command, cwd=PROJECT, text=True).strip().split(';')[0]
        if stage == 'pilot':
            pilots.append(job)
        report['jobs'].append({'stage': stage, 'model': label, 'job_id': job, 'command': command})
        write_json(record / 'submission.json', report)
        print(f'{label} {stage}: {job}', flush=True)


if __name__ == '__main__':
    main()
