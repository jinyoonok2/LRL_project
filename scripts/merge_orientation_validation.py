"""Merge complete house-sharded reset reports; never auto-approve eligibility."""
import argparse
import hashlib
import json
from pathlib import Path

from run_original_door_eval import write_json


def merge_reports(candidates, validation):
    raw = (candidates/'shared/benchmark.json').read_bytes()
    expected = len(json.loads(raw))
    digest = hashlib.sha256(raw).hexdigest()
    rows = []
    reports = sorted(validation.glob('shard_*/report.json'))
    for path in reports:
        report = json.loads(path.read_text())
        if not report['complete'] or report.get('smoke') or report['benchmark_sha256'] != digest:
            raise ValueError(f'Incomplete or mismatched validation shard: {path}')
        if sorted(r['index'] for r in report['rows']) != sorted(report['expected_indices']):
            raise ValueError('Shard did not validate its declared states')
        rows.extend(report['rows'])
    if sorted(r['index'] for r in rows) != list(range(expected)):
        raise ValueError('Validation coverage is incomplete or duplicated')
    return {'complete': True, 'benchmark_sha256': digest, 'candidate_total': expected,
        'rows': sorted(rows, key=lambda r:r['index']), 'policy_run': False, 'approved': False,
        'reset_errors': sum(r['status']=='error' for r in rows), 'shard_reports': list(map(str,reports))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True)
    args=p.parse_args()
    report=merge_reports(args.candidates,args.validation)
    write_json(args.validation/'report.json',report)
    print(f'Validated coverage: {len(report["rows"])} states; {report["reset_errors"]} reset errors. Review still required.')


if __name__=='__main__':main()
