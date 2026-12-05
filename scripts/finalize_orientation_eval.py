"""Freeze a reviewed, model-independent validity mask into paired benchmarks."""
import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from run_original_door_eval import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', type=Path, required=True)
    p.add_argument('--review', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    review = json.loads(args.review.read_text())
    if not review.get('reviewed_before_policy_outcomes'):
        raise ValueError('Freeze the validity mask before policy evaluation')
    report = json.loads(Path(review['validation_report']).read_text())
    if not report['complete']:
        raise ValueError('Incomplete simulator validation')
    expected_hash = hashlib.sha256((args.candidates / 'shared/benchmark.json').read_bytes()).hexdigest()
    if report.get('benchmark_sha256') != expected_hash:
        raise ValueError('Validation report belongs to a different candidate benchmark')
    eligible = review['eligible_indices']
    refs = json.loads((args.candidates / 'shared/references.json').read_text())
    if not eligible or len(eligible) != len(set(eligible)) or any(i not in range(len(refs)) for i in eligible):
        raise ValueError('Invalid eligible-index mask')
    checked = {r['index']: r for r in report['rows']}
    for i in eligible:
        if checked[i]['status'] != 'reset_verified_review_required':
            raise ValueError('An eligible start failed reset validation')
        zero = next(r['index'] for r in refs if r['source_opening_index'] == refs[i]['source_opening_index']
                    and r['yaw_offset_degrees'] == 0)
        if zero not in eligible:
            raise ValueError('Every eligible offset requires its zero-yaw reference')
    excluded = {str(i): review['exclusion_reasons'].get(str(i)) for i in range(len(refs)) if i not in eligible}
    if not all(excluded.values()):
        raise ValueError('Every excluded start needs a reason')
    new_refs = [dict(deepcopy(refs[i]), index=n, candidate_index=i) for n, i in enumerate(eligible)]
    write_json(args.output / 'references.json', new_refs)
    protocol_path = args.candidates / 'protocol.json'
    models = json.loads(protocol_path.read_text()).get('models', ['pretrained', 'house_20k']) if protocol_path.exists() else ['pretrained', 'house_20k']
    filtered = None
    for label in models:
        source = args.candidates / label
        episodes = json.loads((source / 'benchmark.json').read_text())
        selection = json.loads((source / 'selection.json').read_text())
        selection.update(count=len(eligible), references=str((args.output / 'references.json').resolve()),
            upstream_indices=[refs[i]['source_opening_index'] for i in eligible],
            validity_review=str(args.review.resolve()),
            scope='Opening yaw pilot with a shared simulator-reviewed eligibility mask, after expert navigation.')
        current = [episodes[i] for i in eligible]
        if filtered is None:
            filtered = current
            write_json(args.output / 'shared/benchmark.json', filtered)
        elif current != filtered:
            raise ValueError('Models do not share exactly the same eligible states')
        write_json(args.output / label / 'selection.json', selection)
        (args.output / label / 'benchmark.json').symlink_to('../shared/benchmark.json')
    write_json(args.output / 'validity_mask.json', dict(review, exclusions=excluded))
    protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {'models': models}
    protocol.update(status='simulator_reviewed_not_submitted', eligible_states_per_case=len(eligible),
                    total_planned_rollouts=len(eligible)*len(models))
    write_json(args.output / 'protocol.json', protocol)
    print(f'Finalized {len(eligible)} identical eligible starts per model; {len(excluded)} exclusions.')


if __name__ == '__main__':
    main()
