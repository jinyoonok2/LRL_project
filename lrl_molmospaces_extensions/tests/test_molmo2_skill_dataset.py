import importlib.util
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('skill_dataset',Path(__file__).resolve().parents[2]/'scripts/prepare_molmo2_skill_dataset.py')
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)


def test_alignment_merges_and_expert_terminal_phase_is_excluded():
    names, skills = dataset.label_frames([0,1,2,2,3],
        {'navigate':0,'final_align':1,'door_opening:open_door':2,'done':3},
        [False,False,False,True,True])
    assert skills == ['navigate','navigate','open','open',None]
    assert names[1] == 'final_align'
    assert dataset.segments(skills)[-1]['excluded']
    assert dataset.sample_frames(skills,3) == [0,1,2,3]


def test_unknown_phase_is_not_silently_labeled():
    with pytest.raises(ValueError,match='Unmapped'):
        dataset.label_frames([99],{'navigate':0},[False])
    with pytest.raises(ValueError,match='Unknown'):
        dataset.coarse_skill('unknown')


def test_early_simulator_success_does_not_remove_expert_opening():
    _, skills=dataset.label_frames([0,0,2,2,3],
        {'navigate':0,'door_opening:open_door':2,'done':3},
        [False,True,True,True,False])
    assert skills==['navigate','navigate','open','open',None]
    assert dataset.sample_frames(skills,3)==[0,1,2,3]


def test_split_overlap_is_rejected(tmp_path):
    source=tmp_path/'source'
    original=source/'house/train/house_1/one.h5'
    original.parent.mkdir(parents=True)
    with h5py.File(original,'w') as f: f.create_group('traj_0')
    for split in ['train','val']:
        folder=source/'trajectory'/split/'house_1'
        folder.mkdir(parents=True)
        (folder/'one.h5').symlink_to(original)
    with pytest.raises(ValueError,match='overlapping'):
        dataset.partitions(source)


def test_build_exports_chat_images_and_preserves_source(tmp_path):
    import imageio_ffmpeg
    source=tmp_path/'source'
    folder=source/'house/train/house_1'
    folder.mkdir(parents=True)
    for camera in dataset.CAMERAS:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-f','lavfi',
            '-i','color=c=blue:s=32x32:r=10','-frames:v','8','-c:v','libx264',
            '-threads','1','-pix_fmt','yuv420p',str(folder/f'{camera}.mp4')],check=True)
    path=folder/'one.h5'
    with h5py.File(path,'w') as f:
        f.create_dataset('valid_traj_mask',data=[True])
        t=f.create_group('traj_0')
        t.create_dataset('success',data=[False]*6+[True]*2)
        t.create_dataset('obs/extra/policy_phase',data=[0,1,0,6,10,12,12,3])
        t.create_dataset('obs_scene',data=json.dumps({'task_description':'Navigate to the door and open it',
            'policy_dt_ms':100,'policy_phases':{'navigate':0,'final_align':1,'done':3,
            'door_opening:reach_pre_grasp':6,'door_opening:grasp_handle':10,'door_opening:open_door':12}}))
        for camera in dataset.CAMERAS:
            t.create_dataset(f'obs/sensor_data/{camera}',data=np.frombuffer(f'{camera}.mp4'.encode(),dtype=np.uint8))
    alias=source/'trajectory/train/house_1'
    alias.mkdir(parents=True)
    (alias/'one.h5').symlink_to(path)
    before=path.read_bytes()
    output=tmp_path/'output'
    dataset.build(source,output)
    assert path.read_bytes()==before
    rows=[json.loads(line) for line in (output/'trajectory/train/samples.jsonl').read_text().splitlines()]
    assert len(rows)==6 and set(r['skill'] for r in rows)=={'navigate','open'}
    assert all(json.loads(r['messages'][-1]['content'][0]['text'])['skill']==r['skill'] for r in rows)
    assert any(r['recorded_phase']=='final_align' and r['skill']=='navigate' for r in rows)
    assert all(r['frame']<7 for r in rows)
    assert all((output/image).is_file() for r in rows for image in r['images'])
    assert all('recorded_phase' not in r['messages'][0]['content'][-1]['text'] for r in rows)
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['image_count']==18
    with pytest.raises(FileExistsError): dataset.build(source,output)
    with pytest.raises(ValueError,match='unfinished'):
        dataset.build(source,output,resume=True)
    manifest['status']='building'
    (output/'manifest.json').write_text(json.dumps(manifest))
    image_before={p:p.read_bytes() for p in output.glob('images/*/*.jpg')}
    dataset.build(source,output,workers=2,resume=True)
    assert all(p.read_bytes()==value for p,value in image_before.items())
    assert path.read_bytes()==before
    manifest=json.loads((output/'manifest.json').read_text())
    manifest['status']='building'
    (output/'manifest.json').write_text(json.dumps(manifest))
    path.touch()
    with pytest.raises(ValueError,match='Source files changed'):
        dataset.build(source,output,resume=True)
