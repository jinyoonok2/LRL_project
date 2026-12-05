import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from lrl_molmospaces_extensions.training.inputs import audit_handle_annotations


def test_annotation_audit_reports_missing_guidance_and_rejects_bad_coordinates(tmp_path):
    for split in ('train', 'val'):
        path = tmp_path / split / 'house_1/test.h5'
        path.parent.mkdir(parents=True)
        with h5py.File(path, 'w') as f:
            for i, counts in enumerate(([1, 0, 1], [0, 1, 1])):
                f.create_dataset(f'traj_{i}/success', data=[False]*3)
                root=f'traj_{i}/obs/extra/object_image_points/door_handle/head_camera'
                f.create_dataset(root+'/num_points', data=np.array(counts)[:,None])
                f.create_dataset(root+'/points', data=np.full((3,10,2),.5))
    report = audit_handle_annotations(tmp_path)
    assert report['train']['trajectories'] == 2 and report['train']['initial_point_available'] == 1
    assert len(report['train']['missing_initial_points']) == 1
    with h5py.File(tmp_path/'train/house_1/test.h5','a') as f:
        f['traj_0/obs/extra/object_image_points/door_handle/head_camera/points'][0,0,0]=1.5
    with pytest.raises(ValueError, match='coordinates'):
        audit_handle_annotations(tmp_path)


def test_comparison_requires_all_episodes_and_uses_grasp_through_first_success(tmp_path):
    root = Path(__file__).resolve().parents[2]
    import sys
    sys.path.insert(0,str(root/'scripts'))
    spec=importlib.util.spec_from_file_location('compare_grounded',root/'scripts/compare_grounded_training_eval.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    folder=tmp_path/'shard_0'; folder.mkdir()
    row={'index':0,'status':'completed','opening_success':True,
         'grasp_frames_through_first_success':10,'grasp_qualified_success':True}
    (folder/'episode_000.json').write_text(json.dumps(row))
    with pytest.raises(ValueError, match='Incomplete'):
        module.read_rows(tmp_path,2)
    result=module.metrics(module.read_rows(tmp_path,1))
    assert result['opened']==1 and result['grasp_by_first_success']==0 and result['grasp_full_rollout']==1
