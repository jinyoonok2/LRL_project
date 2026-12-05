"""Gate new-recipe rollout evaluation on training, then compare with old 20k."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess

from run_original_door_eval import PROJECT, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', type=Path, required=True)
    p.add_argument('--submit', action='store_true')
    args = p.parse_args()
    record = args.record.resolve()
    if (record/'submission.json').exists():
        raise FileExistsError('Evaluation already submitted')
    protocol = json.loads((record/'protocol.json').read_text())
    train = json.loads((PROJECT/'results/training'/protocol['training_run']/'submission.json').read_text())
    trained = next(j['job_id'] for j in train['jobs'] if j['stage'] == '20000')
    base = ['sbatch', '--parsable', '--account=xna8aw_base', '--chdir='+str(PROJECT),
        '--output=slurm_logs/%x-%A_%a.out', '--error=slurm_logs/%x-%A_%a.err',
        '--partition=gpu', '--gres=gpu:1', '--constraint=h100_94gb', '--cpus-per-task=8', '--mem=96G',
        '--export=ALL,ORIGINAL_DOOR_BENCHMARK='+str(record/'benchmark')
        + ',ORIGINAL_DOOR_OUTPUT='+protocol['new_output']]
    report = {'submitted_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'jobs': [],
        'training_final_job': trained, 'protocol': str(record/'protocol.json')}
    previous = trained
    for stage in ('pilot', 'full', 'comparison'):
        if stage == 'comparison':
            command = ['sbatch', '--parsable', '--account=xna8aw_base', '--partition=cpu',
                '--cpus-per-task=2', '--mem=8G', '--time=00:30:00', '--chdir='+str(PROJECT),
                '--output=slurm_logs/%x-%j.out', '--error=slurm_logs/%x-%j.err',
                '--job-name=grounded-old20k-comparison',
                '--dependency=afterok:'+previous+':'+protocol['old_full_evaluation_job'],
                '--kill-on-invalid-dep=yes', 'scripts/sbatch_grounded_comparison.sh', '--record', str(record)]
        else:
            command = base.copy()
            command[-1] += ',ORIGINAL_DOOR_SHARD_SIZE='+('2' if stage == 'pilot' else '10')
            command += ['--dependency=afterok:'+previous, '--kill-on-invalid-dep=yes',
                '--job-name=grounded-20k-eval-'+stage,
                '--array=0' if stage == 'pilot' else '--array=0-16%1',
                '--time=03:00:00' if stage == 'pilot' else '--time=12:00:00',
                'scripts/sbatch_original_door_eval.sh']
        if not args.submit:
            print(json.dumps({'stage': stage, 'command': command}))
            previous = '<'+stage+'_job>'
            continue
        job = subprocess.check_output(command, cwd=PROJECT, text=True).strip().split(';')[0]
        report['jobs'].append({'stage': stage, 'job_id': job, 'command': command})
        write_json(record/'submission.json', report)
        previous = job
        print(f'{stage}: {job}', flush=True)


if __name__ == '__main__':
    main()
