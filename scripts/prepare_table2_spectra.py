#!/usr/bin/env python3
"""Freeze numerical inputs matching the final pure-spectrum QA and test objects."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from project_utils import ROOT, read, write, sha
from spectral_llm.data.rendering import WAVE, _safe_pickle_loads

CFG = read(ROOT / 'configs/table2_baselines_v2.json')
DATA = ROOT / CFG['data']
CLASSES = ['STAR', 'GALAXY', 'QSO']
ENV = None


def resample_astro(wave, flux, ivar):
    """Linear flux interpolation only between adjacent usable native samples."""
    wave, flux, ivar = (np.asarray(a, float) for a in (wave, flux, ivar))
    good = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    out = np.zeros(len(WAVE), np.float32)
    if len(wave) == len(WAVE) and np.allclose(wave, WAVE, rtol=0, atol=1e-4):
        out[good] = flux[good]
        return out
    right = np.searchsorted(wave, WAVE, side='left')
    exact = (right < len(wave)) & np.isclose(wave[np.minimum(right, len(wave)-1)], WAVE, rtol=0, atol=1e-7)
    exact &= good[np.minimum(right, len(wave)-1)]
    out[exact] = flux[right[exact]]
    inside = (right > 0) & (right < len(wave)) & ~exact
    positions = np.flatnonzero(inside)
    left, rr = right[positions]-1, right[positions]
    usable = good[left] & good[rr] & ((wave[rr]-wave[left]) <= 2.5*np.median(np.diff(wave)))
    positions, left, rr = positions[usable], left[usable], rr[usable]
    fraction = (WAVE[positions]-wave[left])/(wave[rr]-wave[left])
    out[positions] = flux[left]*(1-fraction) + flux[rr]*fraction
    return out


def make_plan():
    source = ROOT / CFG['source']
    parent = read(source / 'report.json')
    assert parent['passed'] and parent['complete']
    for name, digest in parent['file_sha256'].items():
        assert sha(source / name) == digest
    sources = {}
    map_path = ROOT / 'data/generation/multisurvey_v1/render/image_map.jsonl'
    for line in map_path.read_text().splitlines():
        r = json.loads(line)
        if r['epoch'] == 'single':
            sources[r['image']] = {k: r[k] for k in ('source', 'kind', 'pixel_repairs')}
    for r in read(source / 'image_manifest.json'):
        if r.get('epoch', 'single') != 'single' or r['image'] in sources:
            continue
        raw = r['source']
        kind = 'fits' if 'fits' in raw else 'npz' if 'npz' in raw else 'desi'
        sources[r['image']] = {'source': raw, 'kind': kind, 'pixel_repairs': []}
    rows, jobs, source_hashes = {}, {}, {str((source / n).relative_to(ROOT)): sha(source / n)
                                       for n in ('report.json', 'train.json', 'val.json', 'image_manifest.json')}
    for split in ('train', 'val'):
        selected = [r for r in read(source / f'{split}.json') if r['task_type'] in
                    ('joint', 'classification', 'redshift') and r.get('input_modality', 'spectrum') == 'spectrum']
        rows[split] = []
        for r in selected:
            answer = json.loads(r['messages'][-1]['content'])
            cls, z = answer.get('class'), answer.get('redshift')
            assert cls is None or cls in CLASSES
            assert z is None or (type(z) in (int, float) and np.isfinite(z) and z >= 0)
            item = {'sample_id': r['sample_id'], 'target_id': r['target_id'], 'class': cls,
                'class_index': CLASSES.index(cls) if cls else -100, 'redshift': z,
                'task_type': r['task_type'], 'original_image': r['image'], 'survey': r['survey']}
            rows[split].append(item)
            jobs[str(r['target_id'])] = {**sources[r['image']], 'survey': r['survey'], 'image': r['image']}
    for survey, view in CFG['spectrum_views'].items():
        folder = ROOT / CFG['test'] / view
        report = read(folder / 'report.json')
        for name, digest in report['file_sha256'].items():
            assert sha(folder / name) == digest
        source_hashes[str((folder / 'report.json').relative_to(ROOT))] = sha(folder / 'report.json')
        labels = {str(r['target_id']): r for r in read(folder / 'test_labels.json')}
        inputs = read(folder / 'test_joint.json')
        if (folder / 'source_manifest.json').exists():
            raw = {str(r['target_id']): r for r in read(folder / 'source_manifest.json')}
            for r in inputs:
                src = raw[str(r['target_id'])]
                sources[r['image']] = {'kind': 'fits', 'source': {'fits': src['fits'], 'sha256': src['fits_sha256']}, 'pixel_repairs': []}
        rows['test_' + survey] = []
        for r in inputs:
            t = str(r['target_id'])
            label = labels[t]
            item = {'sample_id': r['sample_id'], 'target_id': r['target_id'], 'class': label['class'],
                'class_index': CLASSES.index(label['class']), 'redshift': label['redshift'],
                'task_type': 'joint', 'original_image': r['image'], 'survey': survey}
            rows['test_' + survey].append(item)
            job = {**sources[r['image']], 'survey': survey, 'image': r['image']}
            if t in jobs:
                assert jobs[t] == job
            jobs[t] = job
    ids = {s: {str(r['target_id']) for r in rr} for s, rr in rows.items()}
    assert all(not ids[a] & ids[b] for i, a in enumerate(ids) for b in list(ids)[i+1:])
    targets = sorted(jobs)
    index = {t: i for i, t in enumerate(targets)}
    ordered = []
    for t in targets:
        ordered.append({'target_id': t, 'index': index[t], **jobs[t]})
    for split, selected in rows.items():
        for r in selected:
            r['spectrum_index'] = index[str(r['target_id'])]
        assert len({r['target_id'] for r in selected}) == len(selected)
        write(DATA / f'{split}.json', selected)
    plan = {'targets': targets, 'jobs': ordered, 'source_sha256': source_hashes,
        'counts': {s: len(r) for s, r in rows.items()}, 'seed': CFG['seed'],
        'builder_sha256': sha(__file__), 'class_names': CLASSES}
    if (DATA / 'plan.json').exists():
        assert read(DATA / 'plan.json') == plan
    else:
        write(DATA / 'plan.json', plan)
    return plan


def initialize():
    global ENV
    import lmdb
    ENV = lmdb.open(str(ROOT / 'data/raw/desi.lmdb'), readonly=True, lock=False, readahead=False)


def read_native(job):
    source, kind = job['source'], job['kind']
    if kind == 'desi':
        with ENV.begin() as tx:
            blob = tx.get(str(source['target_id']).encode())
        assert hashlib.sha256(blob).hexdigest() == source['record_sha256']
        raw = _safe_pickle_loads(blob)
        raw = raw.get('spectrum', raw)
        wave, flux, ivar = WAVE.copy(), np.asarray(raw['flux'], float), np.asarray(raw['ivar'], float).copy()
    elif kind == 'npz':
        path = ROOT / source['npz']
        assert sha(path) == source.get('sha256', source.get('npz_sha256'))
        with np.load(path) as z:
            wave = z['wave'].copy() if 'wave' in z else WAVE.copy()
            flux, ivar = z['flux'].copy(), z['ivar'].copy()
    elif kind == 'fits':
        from astropy.io import fits
        path = ROOT / source['fits']
        assert sha(path) == source['sha256']
        with fits.open(path, memmap=False) as hdus:
            d = hdus[1].data
            if job['survey'] == 'SDSS':
                wave, flux, ivar = 10.**np.asarray(d['LOGLAM'], float), np.asarray(d['FLUX'], float), np.asarray(d['IVAR'], float)
                mask = np.asarray(d['AND_MASK'])
            else:
                wave, flux, ivar = (np.asarray(d[k][0], float) for k in ('WAVELENGTH', 'FLUX', 'IVAR'))
                mask = np.asarray(d['ANDMASK'][0])
            ivar = np.where(mask == 0, ivar, 0)
    else:
        raise ValueError(kind)
    for repair in job['pixel_repairs']:
        ivar[repair['pixel'] if isinstance(repair, dict) else repair] = 0
    assert wave.ndim == 1 and wave.shape == flux.shape == ivar.shape and np.all(np.diff(wave) > 0)
    valid = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    assert valid.sum() >= 100
    flux, ivar = np.where(valid, flux, 0), np.where(valid, ivar, 0)
    astro = resample_astro(wave, flux, ivar)
    arrays = [a.astype('float32') for a in (wave, flux, ivar)]
    meta = {'index': job['index'], 'target_id': job['target_id'], 'length': len(wave),
        'valid_pixels': int(valid.sum()), 'wavelength_range': [float(wave[valid][0]), float(wave[valid][-1])],
        'astro_nonzero_pixels': int(np.count_nonzero(astro)), 'source': source,
        'flux_unit': 'relative' if job['survey'] == 'LAMOST' else '1e-17 erg s^-1 cm^-2 Angstrom^-1',
        'pixel_repairs': job['pixel_repairs']}
    return meta, arrays, astro


def build():
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / 'report.json').exists():
        assert read(DATA / 'report.json')['complete']
        return
    plan = make_plan()
    ledger_path = DATA / 'spectrum_provenance.jsonl'
    prior = [json.loads(s) for s in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
    assert [r['index'] for r in prior] == list(range(len(prior)))
    offset = sum(r['length'] for r in prior)
    streams = []
    for name in ('wave', 'flux', 'ivar'):
        path = DATA / f'native_{name}.bin'
        stream = path.open('r+b' if path.exists() else 'w+b')
        stream.truncate(offset * 4)
        stream.seek(offset * 4)
        streams.append(stream)
    astro_path = DATA / 'flux.npy'
    astro = np.load(astro_path, mmap_mode='r+') if astro_path.exists() else np.lib.format.open_memmap(
        astro_path, mode='w+', dtype='float32', shape=(len(plan['jobs']), len(WAVE)))
    assert astro.shape == (len(plan['jobs']), len(WAVE))
    start = time.time()
    try:
        with ledger_path.open('a', buffering=1) as ledger, ProcessPoolExecutor(
                max_workers=CFG['raw_workers'], initializer=initialize) as pool:
            pending = plan['jobs'][len(prior):]
            for meta, arrays, fixed in pool.map(read_native, pending, chunksize=8):
                for stream, arr in zip(streams, arrays):
                    stream.write(arr.tobytes())
                    stream.flush()
                astro[meta['index']] = fixed
                if meta['index'] % 128 == 0:
                    astro.flush()
                meta['offset'] = offset
                offset += meta['length']
                ledger.write(json.dumps(meta) + '\n')
                prior.append(meta)
                if len(prior) % 500 == 0:
                    write(DATA / 'status.json', {'state': 'building', 'completed': len(prior), 'total': len(plan['jobs']), 'elapsed_seconds': time.time()-start})
                    print('Cached native spectra', len(prior), '/', len(plan['jobs']), flush=True)
    finally:
        for stream in streams:
            stream.close()
        astro.flush()
    assert len(prior) == len(plan['jobs'])
    offsets = np.r_[0, np.cumsum([r['length'] for r in prior])].astype(np.int64)
    np.save(DATA / 'native_offsets.npy', offsets)
    files = ['train.json', 'val.json', *[f'test_{s}.json' for s in CFG['spectrum_views']],
             'plan.json', 'flux.npy', 'native_offsets.npy', 'native_wave.bin', 'native_flux.bin', 'native_ivar.bin', 'spectrum_provenance.jsonl']
    report = {'complete': True, 'passed': True, 'counts': plan['counts'], 'objects': len(plan['jobs']),
        'split_overlap': 0, 'reference_labels_edited': False,
        'scope': 'Final v2 pure-spectrum main-task QA only; original supervised fields. Excludes catalog QA and BAL/CL. '
                 'The full VLM has extra catalog, text/evidence and extension supervision; this is not an architecture-only ablation.',
        'input_policy': 'Raw source-matched native flux/ivar/masks and frozen pixel repairs, no smoothing. '
                        'AION receives native arrays through the official codec and one shared DESI spectral token channel. '
                        'AstroCLIP uses its fixed 3600-9824A/0.8A grid, gap-aware interpolation, zero missing coverage and official standardization. '
                        'LAMOST remains relative flux; no physical-unit conversion is invented.',
        'source_sha256': plan['source_sha256'], 'file_sha256': {n: sha(DATA / n) for n in files},
        'native_complete_coverage_for_aion': True, 'astroclip_fixed_grid_pixels': 7781,
        'official_model_weights_unchanged': True}
    write(DATA / 'report.json', report)
    write(DATA / 'status.json', {'state': 'complete', 'objects': len(prior)})
    print(json.dumps(report['counts']), flush=True)


if __name__ == '__main__':
    build()
