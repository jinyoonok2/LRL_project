"""Fail-closed annotation and real-preprocessor checks for grounded training."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np


def audit_handle_annotations(data_root):
    import h5py
    report = {}
    for split in ('train', 'val'):
        rows = []
        for path in sorted((Path(data_root) / split).glob('house_*/*.h5')):
            with h5py.File(path) as data:
                for name in sorted(k for k in data if k.startswith('traj_')):
                    trajectory = data[name]
                    g = trajectory['obs/extra/object_image_points/door_handle/head_camera']
                    counts = np.asarray(g['num_points']).reshape(-1)
                    points = np.asarray(g['points'])
                    if len(counts) != len(trajectory['success']) or points.shape != (len(counts), 10, 2):
                        raise ValueError(f'Handle point frame/shape mismatch: {path}:{name}')
                    if np.any(counts < 0) or np.any(counts > points.shape[1]):
                        raise ValueError('Invalid point count')
                    valid = np.arange(points.shape[1])[None, :] < counts[:, None]
                    xy = points[valid]
                    if not np.isfinite(xy).all() or np.any((xy < 0) | (xy > 1)):
                        raise ValueError(f'Invalid normalized handle coordinates: {path}:{name}')
                    rows.append({'h5': str(path), 'trajectory': name, 'frames': len(counts),
                        'visible_frames': int((counts > 0).sum()), 'initial_point_available': bool(counts[0] > 0)})
        if not rows or not any(r['initial_point_available'] for r in rows):
            raise ValueError(f'No initial handle guidance available in {split}')
        report[split] = {'trajectories': len(rows), 'initial_point_available': sum(r['initial_point_available'] for r in rows),
            'frames': sum(r['frames'] for r in rows), 'visible_frames': sum(r['visible_frames'] for r in rows),
            'missing_initial_points': [r for r in rows if not r['initial_point_available']]}
    report['missing_point_behavior'] = 'Native loader omits the handle tag when invisible; no fabricated coordinates.'
    return report


def validate_model_contract(model, recipe):
    train = recipe['training']
    image = model.mm_preprocessor.image
    required = 3 + int(train['inputs']['extra_conditioning_image'])
    if image.max_images != required or image.crop_mode != 'resize':
        raise ValueError('Unexpected image count or geometry-changing crop mode')
    if image.max_multi_image_crops != train['overrides']['model.mm_preprocessor.image.max_multi_image_crops']:
        raise ValueError('Crop budget differs from recipe')
    if model.num_flow_timestamps != train['overrides']['model.num_flow_timestamps']:
        raise ValueError('Flow training timestamp count differs')
    if model.vision_backbone.use_image_augmentation != train['image_augmentation']:
        raise ValueError('Image augmentation differs')
    return required


def audit_resolved_inputs(cfg, recipe):
    from PIL import Image, ImageDraw
    from olmo.data.synthmanip_config import synthmanip_config_registry
    from olmo.data.synthmanip_dataset import SynthmanipDataset
    from olmo.data.synthmanip_presets import CAMERA_PRESETS
    from olmo.torch_util import seed_all
    seed_all(cfg.seed)
    required = validate_model_contract(cfg.model, recipe)
    train = recipe['training']
    cameras = CAMERA_PRESETS[train['camera_preset']]
    configured = [c for c in synthmanip_config_registry._configs.values()
                  if Path(c.data_path).resolve() == (Path(recipe['output']) / 'data').resolve()]
    if len(configured) != 1:
        raise ValueError('Expected exactly one registered run dataset')
    dc = configured[0]
    if dc.camera_names != cameras or not dc.use_point_prompts or dc.conditioning_frame != 0:
        raise ValueError('Unexpected dataset camera order, prompts, or conditioning frame')
    expected_warp = ['head_camera'] if train['inputs']['head_camera_warp'] else []
    if dc.cameras_to_warp != expected_warp:
        raise ValueError('Dataset warping differs')
    folder = Path(cfg.save_folder)
    rows = []
    for split in ('train', 'val'):
        dataset = SynthmanipDataset(replace(dc, split=split))
        # Use the exact resolved model and native processors, with an additional
        # long-token probe to detect truncation hidden by the training limit.
        processor = cfg.model.build_preprocessor(for_inference=False, is_training=(split == 'train'),
            max_seq_len=cfg.data.sequence_length)
        long_processor = cfg.model.build_preprocessor(for_inference=False, is_training=False,
            max_seq_len=cfg.model.llm.max_sequence_length)
        for index in sorted({0, len(dataset)//2, len(dataset)-1}):
            sample = dataset.get(index, np.random.default_rng(42 + index))
            if len(sample['image']) != required:
                raise ValueError('Raw loader dropped a current or conditioning image')
            processed = processor(sample, rng=np.random.RandomState(42))
            long = long_processor(sample, rng=np.random.RandomState(42))
            # resize mode produces one crop per supplied image; count actual
            # tensors, not declared camera files or allowed maximums.
            if len(processed['images']) != required or len(long['images']) != required:
                raise ValueError('Actual preprocessing dropped required views')
            token_count = len(long['input_tokens'])
            if token_count >= cfg.data.sequence_length:
                raise ValueError(f'Example risks token truncation: {token_count} vs {cfg.data.sequence_length}')
            if len(processed['input_tokens']) != token_count:
                raise ValueError('Training input was truncated')
            pts = sample['object_image_points_conditioning'].get('door_handle', {}).get('head_camera', [])
            if len(pts) and ('door_handle' not in sample['question'] or '<points' not in sample['question']):
                raise ValueError('Available handle annotation missing from task prompt')
            image_hashes = []
            for view, pixels in enumerate(sample['image']):
                pixels = np.asarray(pixels)
                image_hashes.append(hashlib.sha256(pixels.tobytes()).hexdigest())
                path = folder / 'input_examples' / f'{split}_{index}_view{view}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                image = Image.fromarray(pixels)
                if view == required - 1:
                    draw = ImageDraw.Draw(image)
                    for xy in pts:
                        x, y = np.asarray(xy) * [image.width, image.height]
                        draw.ellipse((x-4, y-4, x+4, y+4), outline='red', width=2)
                image.save(path)
            metadata = {k: str(sample['metadata'][k]) for k in ('file_path', 'traj_idx', 'step')}
            rows.append({'split': split, 'trajectory_index': index, 'metadata': metadata,
                'question': sample['question'], 'actual_images': len(processed['images']),
                'untruncated_tokens': token_count, 'image_sha256': image_hashes,
                'handle_points': np.asarray(pts).tolist()})
    if not any(r['handle_points'] for r in rows):
        raise ValueError('No sampled prompt exercised handle grounding')
    report = {'passed': True, 'camera_order': cameras, 'image_order': cameras + ['initial_head_conditioning'],
        'max_images': required, 'flow_training_timestamps': cfg.model.num_flow_timestamps,
        'max_sequence_length': cfg.data.sequence_length, 'rows': rows}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'input_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Actual input audit passed: {len(rows)} samples, {required} images each; no token truncation.', flush=True)


def install_input_audit(recipe):
    from olmo.train import run_trainer as module
    original = module.run_trainer

    def audited(cfg):
        audit_resolved_inputs(cfg, recipe)
        return original(cfg)

    module.run_trainer = audited
