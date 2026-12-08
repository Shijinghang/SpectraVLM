#!/usr/bin/env python3
"""Official spectrum encoders with jointly supervised heads on the final v2 pool."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from project_utils import ROOT, read, write, sha
from train_specialist import Specialist, loss_vector, device_batch, evaluate, metrics, verify_weights

CFG = read(ROOT / 'configs/table2_baselines_v2.json')
DATA = ROOT / CFG['data']
OUT = ROOT / CFG['output']
CLASSES = ['STAR', 'GALAXY', 'QSO']


class Rows(Dataset):
    def __init__(self, split, kind):
        self.rows = read(DATA / f'{split}.json')
        self.kind = kind
        self.array = np.load(DATA / ('aion_tokens.npy' if kind == 'aion' else 'flux.npy'), mmap_mode='r')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = torch.from_numpy(np.array(self.array[r['spectrum_index']], copy=True))
        return {'x': x.long() if self.kind == 'aion' else x.unsqueeze(-1),
            'class': r['class_index'], 'z': r['redshift'] if r['redshift'] is not None else -1., 'index': i}


def tokenize():
    from aion.codecs.spectrum import SpectrumCodec
    from aion.modalities import Spectrum
    from safetensors.torch import load_file
    if (DATA / 'aion_tokenization.json').exists():
        r = read(DATA / 'aion_tokenization.json')
        assert r['complete'] and sha(DATA / 'aion_tokens.npy') == r['tokens_sha256']
        return
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    codec_dir = ROOT / 'models/specialists/aion-base/codecs/spectrum'
    codec = SpectrumCodec(**read(codec_dir / 'config.json'))
    codec.load_state_dict(load_file(str(codec_dir / 'model.safetensors')), strict=True)
    codec = codec.cuda().eval()
    offsets = np.load(DATA / 'native_offsets.npy')
    arrays = [np.memmap(DATA / f'native_{name}.bin', mode='r', dtype='float32') for name in ('wave', 'flux', 'ivar')]
    groups = defaultdict(list)
    for i, length in enumerate(np.diff(offsets)):
        groups[int(length)].append(i)
    dest_path = DATA / 'aion_tokens.npy'
    dest = np.load(dest_path, mmap_mode='r+') if dest_path.exists() else None
    done_path = DATA / 'aion_token_progress.json'
    done = set(read(done_path)['completed_indices']) if done_path.exists() else set()
    start = time.time()
    with torch.inference_mode():
        for length, indices in sorted(groups.items()):
            pending = [i for i in indices if i not in done]
            for lo in range(0, len(pending), 64):
                batch = pending[lo:lo+64]
                w, f, v = [torch.from_numpy(np.stack([a[offsets[i]:offsets[i+1]] for i in batch]).copy()).cuda() for a in arrays]
                x = Spectrum(flux=f, ivar=v, mask=v <= 0, wavelength=w)
                assert not hasattr(x, 'pad_length'), 'Native equal-length batches must not be padded or cropped'
                tokens = codec.encode(x).cpu().numpy()
                assert np.isfinite(tokens).all() and tokens.min() >= 0 and tokens.max() < 32767
                if dest is None:
                    dest = np.lib.format.open_memmap(dest_path, mode='w+', dtype='int16', shape=(len(offsets)-1, tokens.shape[1]))
                assert tokens.shape[1] == dest.shape[1] == 273
                dest[batch] = tokens
                dest.flush()
                done.update(batch)
                write(done_path, {'completed_indices': sorted(done), 'total': len(offsets)-1,
                    'seconds': time.time()-start, 'codec_sha256': sha(codec_dir / 'config.json')})
                print('AION native tokenization', len(done), '/', len(offsets)-1, flush=True)
    assert len(done) == len(offsets)-1
    write(DATA / 'aion_tokenization.json', {'complete': True, 'rows': len(done), 'shape': list(dest.shape),
        'tokens_sha256': sha(dest_path), 'codec_sha256': sha(codec_dir / 'model.safetensors'),
        'native_input_hashes': {n: sha(DATA / n) for n in ('native_wave.bin', 'native_flux.bin', 'native_ivar.bin', 'native_offsets.npy')},
        'uses_native_wavelengths_and_full_coverage': True, 'codec_frozen': True,
        'shared_token_channel': 'tok_spectrum_desi', 'labels_or_redshifts_supplied_to_codec': False})


def train(kind, smoke=False):
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    seed = CFG['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    folder = OUT / kind / ('preflight' if smoke else 'training')
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'summary.json').exists():
        assert read(folder / 'summary.json').get('passed', read(folder / 'summary.json').get('complete'))
        return
    report = read(DATA / 'report.json')
    assert report['passed'] and report['complete']
    for name, digest in report['file_sha256'].items():
        assert sha(DATA / name) == digest, name
    if kind == 'aion':
        assert read(DATA / 'aion_tokenization.json')['complete']
    verify_weights()
    trainset, valset = Rows('train', kind), Rows('val', kind)
    model = Specialist(kind).cuda()
    assert model.task == 'joint'
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': CFG['encoder_learning_rate']},
        {'params': [p for name, p in model.named_parameters() if not name.startswith('encoder.') and p.requires_grad],
         'lr': CFG['head_learning_rate']}], weight_decay=CFG['weight_decay'])
    per_epoch = math.ceil(len(trainset) / CFG['global_batch'])
    total = per_epoch * CFG['epochs']
    warmup = math.ceil(total * CFG['warmup_fraction'])
    def schedule(step):
        if step < warmup:
            return (step+1)/warmup
        return .5*(1+math.cos(math.pi*min(1, (step-warmup)/max(1, total-warmup))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    protocol = {'model': kind, 'config': CFG, 'data_report_sha256': sha(DATA / 'report.json'),
        'implementation_sha256': {p: sha(ROOT / p) for p in ('scripts/train_table2_specialist.py', 'scripts/train_specialist.py')},
        'scope': report['scope'], 'input_policy': report['input_policy'], 'counts': report['counts'],
        'backbone_trainable_parameters': sum(p.numel() for p in model.encoder.parameters() if p.requires_grad),
        'all_trainable_parameters': sum(p.numel() for p in trainable),
        'epochs': 3, 'planned_steps': total, 'warmup_steps': warmup, 'effective_batch': 96,
        'selection': 'minimum validation masked CE/log1p-z loss; no test selection',
        'pretrained_revisions': {name: read(ROOT / 'models/specialists' / name / 'download_manifest.json')['revision']
                                 for name in ('astroclip', 'aion-base')}}
    if (folder / 'protocol.json').exists():
        assert read(folder / 'protocol.json') == protocol
    else:
        write(folder / 'protocol.json', protocol)
    best, first_epoch, step = float('inf'), 0, 0
    last = folder / 'last.pt'
    if last.exists() and not smoke:
        saved = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        first_epoch, step, best = saved['next_epoch'], saved['step'], saved['best']
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
    start = time.time()
    gradient_checked = False
    for epoch in range(first_epoch, CFG['epochs']):
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(trainset, batch_size=CFG['specialist_batch'], shuffle=True,
            generator=generator, num_workers=2, pin_memory=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro, batch in enumerate(loader):
            b = device_batch(batch)
            accumulation = CFG['gradient_accumulation']
            group_start = micro//accumulation*accumulation*CFG['specialist_batch']
            group_size = min(CFG['global_batch'], len(trainset)-group_start)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = model(b['x'])
            vector = loss_vector(output, b)
            assert torch.isfinite(vector).all()
            (vector.sum()/group_size).backward()
            losses.append(float(vector.detach().mean()))
            if (micro+1)%accumulation and micro+1 != len(loader):
                continue
            grad = torch.nn.utils.clip_grad_norm_(trainable, CFG['max_grad_norm'])
            assert torch.isfinite(grad)
            if not gradient_checked:
                checks = {'encoder': any(p.grad is not None and bool(p.grad.abs().max() > 0)
                           for p in model.encoder.parameters() if p.requires_grad),
                          'classifier': model.classifier.weight.grad is not None,
                          'redshift': model.redshift.weight.grad is not None}
                assert all(checks.values()), checks
                write(folder / 'gradient_check.json', {'passed': True, **checks})
                gradient_checked = True
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            status = {'state': 'training', 'step': step, 'total_steps': total,
                'epoch': epoch+(micro+1)/len(loader), 'loss': float(np.mean(losses)),
                'grad_norm_before_clip': float(grad), 'encoder_lr': optimizer.param_groups[0]['lr'],
                'head_lr': optimizer.param_groups[1]['lr'], 'elapsed_seconds': time.time()-start}
            write(folder / 'status.json', status)
            with (folder / 'train_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(status)+'\n')
            losses.clear()
            if step % 10 == 0 or step == 1:
                print(json.dumps(status), flush=True)
            if smoke and step == 3:
                break
        predictions = evaluate(model, valset, 0, 1, 64)
        val = metrics(valset.rows, predictions)
        assert math.isfinite(val['mean_loss'])
        if smoke:
            write(folder / 'summary.json', {'passed': True, 'steps': step, 'validation': val,
                'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30})
            return
        write(folder / f'validation_epoch{epoch+1}.json', val)
        if val['mean_loss'] < best:
            best = val['mean_loss']
            temp = folder / 'best.pt.tmp'
            torch.save({'model': model.state_dict(), 'epoch': epoch+1, 'val_loss': best, 'config': protocol}, temp)
            temp.replace(folder / 'best.pt')
        temp = folder / 'last.pt.tmp'
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'next_epoch': epoch+1, 'step': step, 'best': best, 'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state(), 'numpy_rng': np.random.get_state(), 'python_rng': random.getstate()}, temp)
        temp.replace(last)
    selected = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model'], strict=True)
    assert step == total
    for survey in CFG['spectrum_views']:
        testset = Rows('test_' + survey, kind)
        predictions = evaluate(model, testset, 0, 1, 64)
        raw = [{**row, 'predicted_class': CLASSES[p['class_index']], 'predicted_redshift': p['redshift']}
               for row, p in zip(testset.rows, predictions)]
        dest = OUT / kind / 'evaluation' / survey
        write(dest / 'predictions.json', raw)
        write(dest / 'metrics.json', metrics(testset.rows, predictions))
        write(dest / 'verification.json', {'passed': True, 'n': len(raw), 'unique_objects': len({str(r['target_id']) for r in raw}),
            'predictions_sha256': sha(dest / 'predictions.json'), 'label_conditioned_input': False,
            'test_targets_source_sha256': sha(DATA / f'test_{survey}.json'), 'class_conditioned_redshift_scoring': False})
        (dest / 'COMPLETED').write_text('complete\n')
    write(folder / 'summary.json', {'complete': True, 'epochs': 3, 'steps': step, 'best_epoch': selected['epoch'],
        'best_val_loss': selected['val_loss'], 'training_samples': len(trainset), 'validation_samples': len(valset),
        'seconds': time.time()-start, 'checkpoint_sha256': sha(folder / 'best.pt'),
        'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30})
    write(folder / 'status.json', {'state': 'complete', 'steps': step, 'best_epoch': selected['epoch']})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['tokenize', 'train'])
    p.add_argument('--model', choices=['astroclip', 'aion'])
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    tokenize() if args.stage == 'tokenize' else train(args.model, args.smoke)
