"""Run prequeued policy tasks only after the common validity review is finalized."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from run_original_door_eval import PROJECT


def policy_task_needed(task, cases, eligible_count, candidate_count, smoke=False):
    if cases<1 or not 0<eligible_count<=candidate_count:
        raise ValueError('Invalid finalized matrix size')
    maximum = cases if smoke else cases * math.ceil(candidate_count / 10)
    if not 0 <= task < maximum:
        raise ValueError('Policy task is outside the submitted candidate matrix')
    return smoke or task < cases * math.ceil(eligible_count / 10)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',type=Path,required=True)
    p.add_argument('--stage',choices=('policy-smoke','policy','report'),required=True)
    args=p.parse_args();record=args.record.resolve()
    submitted=json.loads((record/'policy_submission.json').read_text())
    for name,digest in submitted['source_sha256'].items():
        if hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Policy source changed after submission: {name}')
    eligible=record/'eligible'
    mask=json.loads((eligible/'validity_mask.json').read_text())
    if not mask.get('reviewed_before_policy_outcomes'):
        raise ValueError('Shared pre-policy validity review is missing')
    protocol=json.loads((eligible/'protocol.json').read_text())
    candidates=json.loads((record/'candidates/protocol.json').read_text())
    if protocol['models']!=candidates['models']:
        raise ValueError('Finalized cases differ from the queued checkpoint/seed matrix')
    if args.stage!='report':
        task=int(os.environ['SLURM_ARRAY_TASK_ID'])
        if not policy_task_needed(task,len(protocol['models']),protocol['eligible_states_per_case'],
                                  candidates['candidates_per_model'],args.stage=='policy-smoke'):
            print('No reviewed states assigned to this spare task after exclusions.',flush=True)
            return
    from run_robustness_job import main as run
    sys.argv=['run','--record',str(record),'--stage',args.stage]
    run()


if __name__=='__main__':main()
