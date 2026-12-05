import importlib.util
import hashlib
import json
from pathlib import Path
import sys

import pytest

scripts=Path(__file__).resolve().parents[2]/'scripts'
sys.path.insert(0,str(scripts))


def load(name):
    spec=importlib.util.spec_from_file_location(name,scripts/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_house_batches_cover_all_840_states_without_splitting_zero_groups():
    validation=load('validate_orientation_starts')
    episodes=[];refs=[]
    for source in range(168):
        for offset in (0,-10,10,-20,20):
            episodes.append({'house_index':source%12,'language':{'task_description':('Push' if source%2 else 'Pull')+' the door open'}})
            refs.append({'source_opening_index':source,'yaw_offset_degrees':offset})
    batches=[validation.select_validation_indices(episodes,refs,k,12) for k in range(12)]
    assert sorted(i for batch in batches for i in batch)==list(range(840))
    for source in range(168):
        assert sum(all(i in batch for i in range(source*5,source*5+5)) for batch in batches)==1
    smoke=validation.select_validation_indices(episodes,refs,smoke=True)
    assert len(smoke)==10
    assert {episodes[i]['language']['task_description'].split()[0] for i in smoke}=={'Push','Pull'}


def test_merge_rejects_missing_and_duplicate_states(tmp_path):
    merge=load('merge_orientation_validation')
    candidates=tmp_path/'candidates';(candidates/'shared').mkdir(parents=True)
    raw=json.dumps([{},{}]).encode();(candidates/'shared/benchmark.json').write_bytes(raw)
    out=tmp_path/'validation';(out/'shard_0').mkdir(parents=True)
    report={'complete':True,'benchmark_sha256':hashlib.sha256(raw).hexdigest(),'expected_indices':[0],
        'rows':[{'index':0,'status':'reset_verified_review_required'}]}
    (out/'shard_0/report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='coverage'):merge.merge_reports(candidates,out)
    (out/'shard_1').mkdir()
    (out/'shard_1/report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='coverage'):merge.merge_reports(candidates,out)
    report['expected_indices']=[1];report['rows']=[{'index':1,'status':'error'}]
    (out/'shard_1/report.json').write_text(json.dumps(report))
    combined=merge.merge_reports(candidates,out)
    assert combined['complete'] and combined['reset_errors']==1 and not combined['approved']


def test_action_seed_is_explicit_and_does_not_change_reset_seed(monkeypatch):
    evaluation=load('run_original_door_eval')
    monkeypatch.setenv('RBY1_MODEL_ACTION_SEED','999')
    assert evaluation.action_environment({'seed':42,'action_sampling_seed':43})['RBY1_MODEL_ACTION_SEED']=='43'
    assert evaluation.action_environment({'seed':42})['RBY1_MODEL_ACTION_SEED']=='42'


def test_deferred_policy_requests_are_held_and_cover_full_matrix(tmp_path):
    submit=load('submit_robustness')
    (tmp_path/'candidates').mkdir()
    (tmp_path/'candidates/protocol.json').write_text(json.dumps({'models':[str(i) for i in range(6)],'candidates_per_model':840}))
    with pytest.raises(ValueError,match='reviewed'):
        submit.requests(tmp_path,'policy')
    plan=submit.requests(tmp_path,'policy',defer_validity=True)
    assert '--hold' in plan[0][1]
    assert '--array=0-5%2' in plan[0][1]
    assert '--array=0-503%2' in plan[1][1]
    assert plan[-1][0]=='report'


def test_spare_policy_tasks_are_skipped_only_after_shared_exclusions():
    policy=load('run_robustness_policy')
    assert policy.policy_task_needed(497,6,830,840)
    assert not policy.policy_task_needed(498,6,830,840)
    assert policy.policy_task_needed(5,6,830,840,smoke=True)
    with pytest.raises(ValueError,match='outside'):
        policy.policy_task_needed(504,6,830,840)
