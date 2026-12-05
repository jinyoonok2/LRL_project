"""Inspect/queue house-batched validation or reviewed full-scale yaw rollouts."""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess

from run_original_door_eval import PROJECT,write_json


def requests(record,stage,defer_validity=False):
    common=['sbatch','--parsable','--account=xna8aw_base','--chdir='+str(PROJECT),
        '--output=slurm_logs/%x-%A_%a.out','--error=slurm_logs/%x-%A_%a.err']
    gpu=['--partition=gpu','--gres=gpu:1','--constraint=a40|a100_40gb|a100_80gb|h100_94gb',
         '--cpus-per-task=8','--mem=96G']
    tail=['scripts/sbatch_robustness_job.sh','--record',str(record)]
    if stage=='validation':
        return [('smoke',common+gpu+['--job-name=yaw-reset-smoke','--time=02:00:00']+tail+['--stage','smoke']),
            ('validation',common+gpu+['--job-name=yaw-reset-full','--array=0-11%2','--time=08:00:00']+tail+['--stage','validation']),
            ('merge',common+['--partition=cpu','--cpus-per-task=2','--mem=8G','--time=00:30:00','--job-name=yaw-reset-report']+tail+['--stage','merge'])]
    ready=(record/'eligible/validity_mask.json').is_file()
    if not ready and not defer_validity:raise ValueError('No reviewed eligible benchmark')
    protocol=json.loads((record/('eligible' if ready else 'candidates')/'protocol.json').read_text())
    count=len(protocol['models'])*math.ceil((protocol['eligible_states_per_case'] if ready else protocol['candidates_per_model'])/10)
    tail=['scripts/sbatch_robustness_policy.sh','--record',str(record)]
    # H100 is the known inference configuration for both checkpoint formats.
    policy_gpu=['--partition=gpu','--gres=gpu:1','--constraint=h100_94gb','--cpus-per-task=8','--mem=96G']
    hold=['--hold'] if defer_validity else []
    return [('policy-smoke',common+policy_gpu+hold+['--job-name=yaw-policy-smoke',f'--array=0-{len(protocol["models"])-1}%2','--time=02:00:00']+tail+['--stage','policy-smoke']),
        ('policy',common+policy_gpu+['--job-name=yaw-policy-full',f'--array=0-{count-1}%2','--time=12:00:00']+tail+['--stage','policy']),
        ('report',common+['--partition=cpu','--cpus-per-task=2','--mem=8G','--time=00:30:00','--job-name=yaw-policy-report']+tail+['--stage','report'])]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',type=Path,required=True)
    p.add_argument('--stage',choices=('validation','policy'),required=True)
    p.add_argument('--submit',action='store_true')
    p.add_argument('--defer-validity',action='store_true',help='Queue policies held until the shared review is finalized')
    args=p.parse_args(); record=args.record.resolve()
    if not (record/'execution.json').is_file():raise ValueError('Missing execution record')
    if args.defer_validity and args.stage!='policy':raise ValueError('Deferred validity applies only to policy jobs')
    plan=requests(record,args.stage,args.defer_validity)
    destination=record/(args.stage+'_submission.json')
    if not args.submit:
        print(json.dumps(plan,indent=2));return
    if destination.exists():raise FileExistsError('Already submitted; inspect jobs before retry')
    report={'submitted_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':args.stage,'jobs':[],
        'held_for_validity_review':args.defer_validity}
    if args.stage=='policy':
        report['source_sha256']={name:hashlib.sha256((PROJECT/name).read_bytes()).hexdigest() for name in
            ('scripts/run_robustness_policy.py','scripts/sbatch_robustness_policy.sh')}
    previous=None
    if args.defer_validity:
        validation=json.loads((record/'validation_submission.json').read_text())
        previous=next(j['job_id'] for j in validation['jobs'] if j['stage']=='merge')
    for name,command in plan:
        if previous:
            dep='afterany' if name in ('merge','report') else 'afterok'
            command[1:1]=['--dependency='+dep+':'+previous,'--kill-on-invalid-dep=yes']
        job=subprocess.check_output(command,cwd=PROJECT,text=True).strip().split(';')[0]
        report['jobs'].append({'stage':name,'job_id':job,'command':command})
        write_json(destination,report);previous=job
        print(f'{name}: {job}',flush=True)


if __name__=='__main__':main()
