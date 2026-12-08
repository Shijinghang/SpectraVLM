#!/usr/bin/env python3
"""Freeze the current four corpora into one deduplicated, split-preserving dataset."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from project_utils import ROOT, read, write, sha

SOURCES = ('core', 'extensions', 'catalog', 'highz_multimodal')
DEST = ROOT / 'data/train/full_v1'


def images(row):
    return row.get('images') or ([row['image']] if row.get('image') else [])


def fingerprint(row):
    return hashlib.sha256(json.dumps([images(row), row['messages']], sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()


def build():
    merged = {}; source_files = {}; audit = {}; source_rows = []; manifests = {}
    for split in ('train', 'val'):
        rows = []; by_id = {}; by_content = {}; audit[split] = {}
        for source in SOURCES:
            directory = ROOT / 'data/train' / source
            report = read(directory / 'report.json')
            assert report.get('complete', report.get('passed', False)), source
            for name, expected in report['file_sha256'].items():
                assert sha(directory / name) == expected, (source, name)
            path = directory / f'{split}.json'
            source_files[str(path.relative_to(ROOT))] = sha(path)
            source_files[str((directory / 'report.json').relative_to(ROOT))] = sha(directory / 'report.json')
            for item in read(directory / 'image_manifest.json'):
                if item['image'] in manifests:
                    assert manifests[item['image']] == item['sha256']
                manifests[item['image']] = item['sha256']
            added = duplicate = 0
            for row in read(path):
                assert row['split'] in (('train', 'training') if split == 'train' else ('val', 'validation'))
                digest = fingerprint(row); sample_id = row['sample_id']
                if sample_id in by_id:
                    assert by_id[sample_id] == digest, f'Conflicting sample_id: {sample_id}'
                by_id[sample_id] = digest
                if digest in by_content:
                    duplicate += 1
                    source_rows.append({'split': split, 'source': source, 'sample_id': sample_id,
                                        'duplicate_of': by_content[digest]})
                    continue
                by_content[digest] = sample_id
                assert images(row) or row.get('input_modality') == 'catalog_only'
                for message in row['messages']:
                    assert isinstance(message['content'], str)
                    if message['role'] == 'assistant':
                        assert isinstance(json.loads(message['content']), dict)
                rows.append(row); added += 1
                source_rows.append({'split': split, 'source': source, 'sample_id': sample_id})
            audit[split][source] = {'kept': added, 'duplicate_replay_removed': duplicate}
        assert len({r['sample_id'] for r in rows}) == len(rows)
        merged[split] = rows
    ids = {s: {str(r.get('group_id', r['target_id'])) for r in rr} for s, rr in merged.items()}
    target_ids = {s: {str(r['target_id']) for r in rr} for s, rr in merged.items()}
    assert not ids['train'] & ids['val']
    assert not target_ids['train'] & target_ids['val']
    protected = {}; test_ids = set(); test_images = set()
    for path in sorted((ROOT / 'data/test').rglob('*.json')):
        protected[str(path.relative_to(ROOT))] = sha(path)
        if path.name not in ('test_joint.json', 'extension_test_inputs.json'):
            continue
        for row in read(path):
            test_ids.add(str(row['target_id']))
            test_ids.add(str(row.get('group_id', row['target_id'])))
            test_images.update(images(row))
    assert not (ids['train'] | ids['val'] | target_ids['train'] | target_ids['val']) & test_ids
    split_images = {s: {p for r in rr for p in images(r)} for s, rr in merged.items()}
    assert not split_images['train'] & split_images['val']
    assert not (split_images['train'] | split_images['val']) & test_images
    used_images = split_images['train'] | split_images['val']
    from PIL import Image
    for path in sorted(used_images):
        assert sha(ROOT / path) == manifests[path], path
        with Image.open(ROOT / path) as im:
            assert im.size == (1536, 512), path
            im.verify()
    DEST.mkdir(parents=True, exist_ok=True)
    for split, rows in merged.items():
        write(DEST / f'{split}.json', rows)
    write(DEST / 'image_manifest.json', [{'image': p, 'sha256': manifests[p]} for p in sorted(used_images)])
    write(DEST / 'provenance.json', {'sources': source_files, 'rows': source_rows,
                                  'protected_test_files': protected, 'source_audit': audit})
    report = {'complete': True, 'passed': True, 'training_rows': len(merged['train']),
              'validation_rows': len(merged['val']), 'unique_objects': {s: len(v) for s, v in ids.items()},
              'sources': audit, 'answers_and_images_unchanged': True,
              'train_validation_overlap': 0, 'train_test_overlap': 0, 'image_split_overlap': 0,
              'counts': {s: dict(Counter(r['task_type'] + ':' + r.get('input_modality', 'spectrum')
                                       for r in rr)) for s, rr in merged.items()},
              'file_sha256': {n: sha(DEST / n) for n in ('train.json', 'val.json', 'image_manifest.json', 'provenance.json')}}
    write(DEST / 'report.json', report)
    print(json.dumps(report, indent=2))


def tokens():
    from spectral_llm.training.vl_baseline import make_processor, chat_messages, VLDataCollator
    processor = make_processor('models/Qwen3.5-9B', enable_thinking=False)
    image_id = processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    maximum = {}; longest = {}; lengths = {}; rows = read(DEST / 'train.json') + read(DEST / 'val.json')
    for row in rows:
        text = processor.apply_chat_template(chat_messages(row), tokenize=False,
                    add_generation_prompt=False, enable_thinking=False)
        ids = processor.tokenizer.encode(text, add_special_tokens=False)
        nimages = len(images(row)); assert ids.count(image_id) == nimages
        length = len(ids) + nimages * 767
        assert length <= 4096, (row['sample_id'], length)
        lengths[row['sample_id']] = length
        style = 'explanation' if 'reason' in json.loads(row['messages'][-1]['content']) else 'direct'
        group = ':'.join((row['task_type'], row.get('input_modality', 'spectrum'), row.get('mode', 'single'), style))
        if length > maximum.get(group, 0):
            maximum[group] = length; longest[group] = row
    collator = VLDataCollator(processor, 4096)
    padded_collator = VLDataCollator(processor, 4096, pad_to_multiple_of=128)
    padding_checks = []
    for group, row in longest.items():
        batch = collator([row]); assert batch['input_ids'].shape[1] == maximum[group]
        labels = batch['labels'][0]; decoded = processor.tokenizer.decode(labels[labels != -100], skip_special_tokens=True).strip()
        answers = [m['content'] for m in row['messages'] if m['role'] == 'assistant']
        assert all(answer in decoded for answer in answers), group
        assert int((labels != -100).sum()) < len(labels)
        padded = padded_collator([row]); n = batch['input_ids'].shape[1]
        assert padded['input_ids'].shape[1] % 128 == 0
        assert (batch['input_ids'] == padded['input_ids'][:, :n]).all()
        assert (batch['labels'] == padded['labels'][:, :n]).all()
        assert (padded['labels'][:, n:] == -100).all() and (padded['attention_mask'][:, n:] == 0).all()
        padding_checks.append({'sample_id': row['sample_id'], 'original_tokens': n,
                               'padded_tokens': padded['input_ids'].shape[1]})
    write(DEST / 'token_lengths.json', lengths)
    write(DEST / 'preflight_examples.json', list(longest.values()))
    result = {'passed': True, 'rows': len(rows), 'max_tokens': max(maximum.values()),
              'max_tokens_by_condition': maximum, 'max_sequence_length': 4096,
              'actual_collator_and_assistant_mask_checked': True, 'dataset_report_sha256': sha(DEST / 'report.json')}
    write(DEST / 'token_verification.json', result)
    write(DEST / 'padded_collator_verification.json', {'passed': True, 'checks': padding_checks,
          'padding_multiple': 128, 'original_inputs_and_targets_preserved': True,
          'padded_positions_excluded_from_loss': True, 'dataset_report_sha256': sha(DEST / 'report.json')})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['build', 'tokens'])
    parser.add_argument('--output', help='Dataset directory for build or token verification')
    args = parser.parse_args()
    if args.output: DEST = ROOT / args.output
    build() if args.stage == 'build' else tokens()
