"""Dispatch a frozen orientation validation or model/seed rollout array task."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from run_original_door_eval import evaluate, summarize_locked


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('smoke','validation','merge','policy-smoke','policy','report'),required=True)
    p.add_argument('--record',type=Path,required=True)
    p.add_argument('--shard-size',type=int,default=10)
    args=p.parse_args()
    record=args.record.resolve()
    state=json.loads((record/'execution.json').read_text())
    from run_original_door_eval import PROJECT
    for name,digest in state.get('source_sha256',{}).items():
        if hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Submitted source changed; inspect and record the revision before running: {name}')
    candidates=record/'candidates'
    output=Path(state['output'])
    task=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))
    if args.stage=='report':
        from summarize_robustness import summarize
        if not summarize(record)['complete']:raise SystemExit('Policy results incomplete')
        return
    if args.stage=='merge':
        from merge_orientation_validation import merge_reports
        from run_original_door_eval import write_json
        report=merge_reports(candidates,output/'validation')
        write_json(output/'validation/report.json',report)
        return
    if args.stage in ('smoke','validation'):
        import sys
        from validate_orientation_starts import main as validate
        sys.argv=['validate','--candidates',str(candidates),'--output',str(output/('smoke' if args.stage=='smoke' else f'validation/shard_{task}'))]
        if args.stage=='smoke':sys.argv+=['--smoke']
        else:sys.argv+=['--shard',str(task),'--num-shards','12','--allow-invalid-resets']
        validate()
        return
    eligible=record/'eligible'
    if not (eligible/'validity_mask.json').is_file():raise ValueError('Finalize the validity review before policies')
    protocol=json.loads((eligible/'protocol.json').read_text())
    n=math.ceil(protocol['eligible_states_per_case']/args.shard_size)
    models=protocol['models']
    if task>=len(models)*(1 if args.stage=='policy-smoke' else n):raise ValueError('Policy array task out of range')
    label=models[task%len(models)]
    benchmark=eligible/label
    destination=output/'rollouts'/label
    try:evaluate(benchmark,destination,task//len(models),2 if args.stage=='policy-smoke' else args.shard_size)
    finally:summarize_locked(benchmark,destination)


if __name__=='__main__':main()
