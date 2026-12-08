#!/usr/bin/env python3
"""Check catalog inputs, immutable labels, split isolation and exact VLM token lengths."""
import argparse
import json
from collections import Counter
from pathlib import Path

from project_utils import ROOT, read, write, sha
from build_catalog_qa import stable, validate_teacher, test_directory


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/catalog_qa.json')
    p.add_argument('--require-complete', action='store_true')
    p.add_argument('--tokens', action='store_true', help='Run with the qwen35-fast-cu124 Python environment')
    p.add_argument('--direct', action='store_true', help='Verify the completed direct-only export')
    args = p.parse_args(); cfg = read(ROOT / args.config)
    root = ROOT / cfg['catalog_root']; out = ROOT / cfg['generation_root']; d = ROOT / cfg['training_root']
    if args.direct:
        d = ROOT / (cfg['training_root'] + '_direct')
    report = read(d / 'report.json')
    if args.require_complete:
        assert report['complete'] and not report.get('teacher_pending', 0), 'Dataset generation incomplete'
    objects = {r['target_id']: r for r in read(root / 'objects.json')}
    observations = {r['target_id']: r for r in read(root / 'observations.json')}
    jobs = {r['sample_id']: r for r in read(out / 'requests.json')}
    for name, h in report['file_sha256'].items():
        assert sha(d / name) == h
    rows = read(d / 'train.json'); val = read(d / 'val.json')
    assert len(rows) == len({r['target_id'] for r in rows})
    ids = {split: set() for split in ['train', 'validation', 'test']}
    for r in rows + val:
        ref = objects[r['target_id']]; obs = observations[r['target_id']]
        assert ref['split'] == r['split']; ids[r['split']].add(r['target_id'])
        expected = {'class': ref['class'], 'redshift': ref['redshift']}
        answer = json.loads(r['messages'][-1]['content'])
        assert {k: answer[k] for k in expected} == expected
        assert r['provenance']['observation_sha256'] == stable(obs)
        assert [m['role'] for m in r['messages']] == ['system', 'user', 'assistant']
        assert (r['image'] is None) == (r['input_modality'] == 'catalog_only')
        if r['image']:
            assert r['image'] == ref['image'] and (ROOT / r['image']).exists()
        assert all(m['survey'] != 'GaiaDR3' for m in obs['photometry'])
        assert len(obs['photometry']) == len({m['band'] for m in obs['photometry']})
        if r['answer_style'] == 'explanation':
            job = jobs[r['sample_id']]; validate_teacher(answer, job)
            raw = read(ROOT / r['provenance']['raw_response'])
            assert raw['response']['choices'][0]['message']['content'] == r['messages'][-1]['content'], 'Teacher answer edited'
    all_test = []
    for modality in ['joint', 'catalog_only']:
        td = test_directory(cfg, modality); tr = read(td / 'report.json')
        for name, h in tr['file_sha256'].items():
            assert sha(td / name) == h
        inp = read(td / 'test_joint.json'); labels = read(td / 'test_labels.json')
        assert len(inp) == len(labels) == len({r['target_id'] for r in inp})
        assert {r['target_id'] for r in inp} == {r['target_id'] for r in labels}
        for r in inp:
            assert objects[r['target_id']]['split'] == 'test'
            assert [m['role'] for m in r['messages']] == ['system', 'user']
            assert (r['image'] is None) == (modality == 'catalog_only')
            ids['test'].add(r['target_id'])
        all_test += inp
    assert not ids['train'] & ids['validation'] and not (ids['train'] | ids['validation']) & ids['test']
    selection = read(root / 'selection.json')
    for name, h in selection['source_sha256'].items():
        assert sha(ROOT / name) == h, 'An original dataset changed'
    result = {'passed': True, 'generation_complete': report['complete'], 'train': len(rows), 'validation': len(val),
              'test_objects': len(ids['test']), 'label_mismatches': 0, 'split_overlap': 0, 'manual_answer_edits': 0,
              'counts': dict(Counter(r['input_modality'] for r in rows)), 'original_data_unchanged': True}
    if args.tokens:
        from spectral_llm.training.vl_baseline import make_processor, chat_messages, VLDataCollator
        processor = make_processor('models/Qwen3.5-9B', enable_thinking=False)
        image_id = processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        maximum = {}; longest = {}
        for r in rows + val + all_test:
            answer = r['messages'][-1]['role'] == 'assistant'
            text = processor.apply_chat_template(chat_messages(r, answer), tokenize=False,
                        add_generation_prompt=not answer, enable_thinking=False)
            token_ids = processor.tokenizer.encode(text, add_special_tokens=False)
            nimages = 1 if r.get('image') else 0
            assert token_ids.count(image_id) == nimages
            # Exact image processor replaces each placeholder with 768 tokens for fixed 1536x512 charts.
            length = len(token_ids) + nimages * 767
            group = ('joint' if nimages else 'catalog_only') + (':train' if answer else ':inference')
            if length > maximum.get(group, 0):
                maximum[group] = length; longest[group] = r
        max_seq = max(4096, ((max(maximum.values()) + 511) // 512) * 512)
        collator = VLDataCollator(processor, max_seq)
        for group, r in longest.items():
            c = collator if r['messages'][-1]['role'] == 'assistant' else VLDataCollator(processor, max_seq, inference=True)
            encoded = c([r]); assert encoded['input_ids'].shape[1] == maximum[group], group
        result.update(max_tokens_by_condition=maximum, recommended_max_sequence_length=max_seq,
                      collator_verified=True, tokenizer_scope='All exported train, validation and both test conditions; longest rows through actual image processor')
    name = ('direct_' if args.direct else '') + ('token_verification.json' if args.tokens else 'verification.json')
    write(out / name, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
