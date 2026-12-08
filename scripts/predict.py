#!/usr/bin/env python3
"""Run greedy inference on spectra and/or a catalog conversation."""
import argparse

from project_utils import ROOT, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', nargs='+')
    parser.add_argument('--messages', help='JSON system/user conversation with optional prior assistant turns')
    parser.add_argument('--model', help='Local directory containing the Qwen3.5-9B base checkpoint')
    parser.add_argument('--checkpoint', help='Local directory containing the SpectraVLM adapter')
    parser.add_argument('--question', help='Custom question for the default spectrum prompt')
    parser.add_argument('--explain', action='store_true', help='Use the default evidence and explanation prompt')
    parser.add_argument('--max-new-tokens', type=int)
    args = parser.parse_args()
    if not (args.images or args.messages):
        parser.error('provide --images or --messages')
    if args.messages and (args.explain or args.question):
        parser.error('put the question and requested answer format in the supplied messages')

    import torch
    from spectral_llm.training.vl_baseline import VLDataCollator, load_vl, make_processor

    cfg = read(ROOT / 'configs/inference.json')
    if args.model:
        cfg['model'] = args.model
    checkpoint = ROOT / (args.checkpoint or cfg['checkpoint'])
    if not (checkpoint / 'adapter_model.safetensors').is_file():
        parser.error(f'adapter_model.safetensors is missing from {checkpoint}')
    if args.messages:
        messages = read(ROOT / args.messages)
    else:
        style = 'evidence_reason' if args.explain else 'direct'
        messages = read(ROOT / 'prompts/inference.json')[style]
        if args.question:
            messages[-1]['content'] = args.question

    torch.set_num_threads(4)
    torch.manual_seed(cfg['seed'])
    torch.cuda.set_device(0)
    processor = make_processor(cfg['model'], enable_thinking=False)
    processor.tokenizer.padding_side = 'left'
    collator = VLDataCollator(processor, cfg['max_sequence_length'], inference=True)
    batch = collator([{'images': args.images or [], 'messages': messages}]).to('cuda')
    model = load_vl(cfg, adapter=checkpoint).cuda().eval()
    new_tokens = args.max_new_tokens or (1536 if args.explain or args.messages else 64)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        output = model.generate(
            **batch, max_new_tokens=new_tokens, do_sample=False, use_cache=True,
            logits_to_keep=1, eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    continuation = output[0, batch['input_ids'].shape[1]:]
    print(processor.tokenizer.decode(continuation, skip_special_tokens=True))


if __name__ == '__main__':
    main()
