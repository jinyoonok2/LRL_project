"""Offline Molmo2 image inference check; outputs suggestions, never robot actions."""
import argparse
import json
import os
from pathlib import Path

SKILLS = {'navigate', 'align', 'open', 'verify', 'retry', 'stop'}


def parse_decision(text):
    cleaned = text.strip()
    if cleaned.startswith('```json') and cleaned.endswith('```'):
        cleaned = cleaned[7:-3].strip()
    decision = json.loads(cleaned)
    if not isinstance(decision, dict) or set(decision) != {'skill', 'target'}:
        raise ValueError('Expected exactly skill and target keys')
    if decision['skill'] not in SKILLS or not isinstance(decision['target'], str) or not decision['target'].strip():
        raise ValueError('Unknown skill or empty target')
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('/bigtemp/xna8aw/LRL/hf_models/Molmo2-8B'))
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--mode', choices=['describe', 'plan'], default='describe')
    parser.add_argument('--goal', default='Navigate to the door and open it.')
    parser.add_argument('--state-json', type=Path, help='Optional structured observations and previous outcomes')
    parser.add_argument('--validate-only', action='store_true', help='CPU processor/input check; no model weights loaded')
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.output.exists():
        parser.error('Use a positive token budget and a new output filename')
    project = Path(__file__).resolve().parents[1]
    os.environ.setdefault('HF_HOME', str(project / 'results/molmo2_setup/huggingface'))
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    from PIL import Image
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    model_path = args.model.resolve()
    manifest = json.loads((model_path / 'download_manifest.json').read_text())
    if manifest['repo'] != 'allenai/Molmo2-8B' or manifest['status'] != 'complete':
        raise ValueError('Expected a complete, verified official Molmo2-8B download')
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    image = Image.open(args.image).convert('RGB')
    image.thumbnail((768, 768))
    state = json.loads(args.state_json.read_text()) if args.state_json else {}
    prompt = ('Describe the visible robot, door, and handle. Distinguish visible evidence from uncertain contact.'
              if args.mode == 'describe' else
              'Choose one next skill for a robot coordinator. Allowed skills: navigate, align, open, verify, retry, stop. '
              'Return only JSON with exactly skill and target keys. Do not claim success without evidence. '
              f'Goal: {args.goal}\nRecorded state and previous outcomes: {json.dumps(state)}')
    messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_tensors='pt', return_dict=True)
    report = {'model': str(model_path), 'revision': manifest['revision'], 'image': str(args.image.resolve()),
              'mode': args.mode, 'prompt': prompt, 'input_shapes': {k:list(v.shape) for k,v in inputs.items() if hasattr(v,'shape')},
              'status': 'processor_validated' if args.validate_only else 'running', 'executes_robot_actions': False}
    if not args.validate_only:
        if not torch.cuda.is_available():
            raise RuntimeError('Model inference requires a GPU allocation; use --validate-only on CPU')
        model = AutoModelForImageTextToText.from_pretrained(model_path, trust_remote_code=True,
            local_files_only=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa').eval()
        inputs = {k:v.to(model.device) if hasattr(v,'to') else v for k,v in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        text = processor.tokenizer.decode(generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        if not text:
            raise ValueError('Model generated no text')
        report.update(status='generated', text=text, peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
        if args.mode == 'plan':
            try:
                report['decision'] = parse_decision(text)
                report['decision_valid'] = True
            except (ValueError, TypeError) as exc:
                report.update(decision_valid=False, decision_error=str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if report.get('decision_valid') is False:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
