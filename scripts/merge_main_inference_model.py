#!/usr/bin/env python3
"""Inference-only FP32 LoRA merge of the selected full-task model; preserve vision."""
import argparse
from pathlib import Path
from project_utils import ROOT, read, write, sha


def main():
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='models/SpectraVLM-9B')
    parser.add_argument('--output', default='models/SpectraVLM-9B-merged')
    args = parser.parse_args()
    source, output = ROOT / args.checkpoint, ROOT / args.output
    digest = sha(source / 'adapter_model.safetensors')
    if (output / 'MERGE_VERIFIED.json').exists():
        saved = read(output / 'MERGE_VERIFIED.json')
        assert saved['adapter_sha256'] == digest
        for name, value in saved['weight_hashes'].items():
            assert sha(output / name) == value
        print('Existing full-task inference merge verified', flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    assert not list(output.glob('*.safetensors')), 'Partial merge exists; inspect before resuming'
    torch.set_num_threads(8)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        ROOT / 'models/Qwen3.5-9B', local_files_only=True, dtype=torch.float32,
        device_map='cpu', attn_implementation='eager')
    model = PeftModel.from_pretrained(model, source, is_trainable=False).merge_and_unload(safe_merge=True).to(torch.bfloat16)
    state = model.state_dict()
    checked = 0
    with safe_open(source / 'adapter_model.safetensors', framework='pt', device='cpu') as tensors:
        for name in tensors.keys():
            if '.visual.' not in name:
                continue
            target = name.removeprefix('base_model.model.').replace('.modules_to_save.default.', '.')
            assert target in state and torch.equal(state[target], tensors.get_tensor(name).to(torch.bfloat16)), name
            checked += 1
    assert checked > 0
    model.save_pretrained(output, safe_serialization=True, max_shard_size='4GB')
    AutoProcessor.from_pretrained(source, local_files_only=True).save_pretrained(output)
    assert sha(source / 'adapter_model.safetensors') == digest
    write(output / 'MERGE_VERIFIED.json', {
        'source': str(source.relative_to(ROOT)), 'adapter_sha256': digest,
        'vision_tensors_verified': checked, 'merge_dtype': 'FP32 then BF16 export',
        'original_checkpoint_unchanged': True,
        'weight_hashes': {p.name: sha(p) for p in output.glob('*.safetensors')}})
    print('Main full-task merge verified:', checked, 'trained visual tensors', flush=True)


if __name__ == '__main__':
    main()
