"""Report yaw performance per checkpoint/seed with paired zero-yaw references."""
import argparse
import json
from pathlib import Path

from run_original_door_eval import write_json


def summarize(record):
    execution=json.loads((record/'execution.json').read_text())
    protocol=json.loads((record/'eligible/protocol.json').read_text())
    refs=json.loads((record/'eligible/references.json').read_text())
    reference={r['index']:r for r in refs}
    cases=[]
    for label in protocol['models']:
        selection=json.loads((record/'eligible'/label/'selection.json').read_text())
        folder=Path(execution['output'])/'rollouts'/label
        rows=[json.loads(p.read_text()) for p in folder.glob('shard_*/episode_*.json')]
        ids=[r['index'] for r in rows]
        if len(ids)!=len(set(ids)) or not set(ids)<=set(reference):raise ValueError('Invalid policy episode indices')
        done={r['index']:r for r in rows if r['status']=='completed'}
        by_state={(reference[i]['source_opening_index'],reference[i]['yaw_offset_degrees']):r for i,r in done.items()}
        offsets=[]
        for offset in protocol['offsets_degrees']:
            selected=[(source,row) for (source,yaw),row in by_state.items() if yaw==offset]
            paired=[(row,by_state[source,0]) for source,row in selected if (source,0) in by_state]
            pert=sum(row['opening_success'] for row,zero in paired)
            zero=sum(zero['opening_success'] for row,zero in paired)
            offsets.append({'yaw_degrees':offset,'completed':len(selected),
                'opened':sum(row['opening_success'] for source,row in selected),
                'grasp_by_first_success':sum(row['opening_success'] and (row.get('grasp_frames_through_first_success') or 0)>=30 for source,row in selected),
                'paired_sources':len(paired),'paired_zero_opened':zero,'paired_perturbed_opened':pert,
                'paired_change_percentage_points':100*(pert-zero)/len(paired) if paired else None})
        cases.append({'case':label,'checkpoint':selection.get('base_model',label),
            'action_seed':selection.get('action_sampling_seed',42),'expected':len(refs),
            'completed':len(done),'errors':len(rows)-len(done),'missing':len(refs)-len(rows),'offsets':offsets})
    report={'complete':all(c['completed']==c['expected'] and not c['errors'] for c in cases),'cases':cases,
        'scope':'Per-seed, per-offset results with paired zero references; repeated orientations/seeds are not independent environments.'}
    write_json(record/'summary.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--record',type=Path,required=True)
    args=p.parse_args();report=summarize(args.record.resolve())
    print(json.dumps(report,indent=2))
    if not report['complete']:raise SystemExit('Evaluation incomplete; inspect missing/error counts')


if __name__=='__main__':main()
