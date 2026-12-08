from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
from pathlib import Path
import time
import numpy as np
from project_utils import ROOT, read, write, sha
from spectral_llm.data import native_rendering as nr
from spectral_llm.data.rendering import WAVE, _safe_pickle_loads
from .common import CFG, GEN, TEST, images, jsonl, append, status


def dataset_pairs():
    pairs = [(CFG['source_train'], str((GEN/'existing').relative_to(ROOT)))]
    for name in ['final_spectrum', 'final_joint', 'final_catalog_only', 'highz_spectrum',
                 'highz_joint', 'highz_catalog_only', 'extensions', 'cross_survey']:
        pairs.append((f'data/test/display_v2/{name}', str((TEST/name).relative_to(ROOT))))
    return pairs


def make_plan():
    path = GEN/'render/plan.json'
    if path.exists(): return read(path)
    previous = read(ROOT/'results/supported_render_v2/plan.json')
    old_jobs = {image: {**job, 'epoch': epoch} for job in previous['jobs']
                for image, epoch in job['old_images'].items()}
    mapping = {r['new']: old_jobs[r['old']] for r in jsonl(ROOT/'results/supported_render_v2/image_map.jsonl')}
    refs = set(); frozen = {}; datasets = []
    for source, destination in dataset_pairs():
        directory = ROOT/source; report = read(directory/'report.json')
        for name, digest in report['file_sha256'].items():
            assert sha(directory/name) == digest
            frozen[f'{source}/{name}'] = digest
        frozen[f'{source}/report.json'] = sha(directory/'report.json')
        for name in ['train.json', 'val.json', 'test_joint.json', 'extension_test_inputs.json']:
            if (directory/name).exists():
                for row in read(directory/name): refs.update(images(row))
        datasets.append({'source': source, 'destination': destination})
    jobs = {}
    for image in sorted(refs):
        src = copy.deepcopy(mapping[image]); key = src['key']; epoch = src.pop('epoch')
        if key not in jobs:
            jobs[key] = {k: v for k, v in src.items() if k not in ('old_images', 'old_image_sha256')}
            jobs[key]['images'] = {}
        jobs[key]['images'][image] = epoch
    plan = {'policy': nr.POLICY, 'source_sha256': frozen, 'datasets': datasets,
            'images': len(refs), 'jobs': list(jobs.values()),
            'renderer_sha256': sha(ROOT/'code/spectral_llm/spectral_llm/data/native_rendering.py')}
    write(path, plan); return plan


def load_job(job):
    src = job['source']; kind = job['kind']
    if kind == 'desi':
        import lmdb
        with lmdb.open(str(ROOT/src['store']), readonly=True, lock=False, readahead=False) as env:
            with env.begin() as tx: blob = tx.get(str(src['target_id']).encode())
        assert hashlib.sha256(blob).hexdigest() == src['record_sha256']
        obj = _safe_pickle_loads(blob); obj = obj.get('spectrum', obj)
        flux, ivar = np.asarray(obj['flux'], float), np.asarray(obj['ivar'], float).copy()
        wave = WAVE
    elif kind == 'npz':
        p = ROOT/src['npz']; assert sha(p) == src.get('sha256', src.get('npz_sha256'))
        with np.load(p) as z:
            flux, ivar = z['flux'].copy(), z['ivar'].copy()
            wave = z['wave'].copy() if 'wave' in z else WAVE
    elif kind == 'fits':
        p = ROOT/src['fits']; assert sha(p) == src['sha256']
        return {'single': nr.read_fits(p, src['survey'])}, src['survey']
    elif kind == 'cl_pair':
        p, fp = ROOT/src['npz'], ROOT/src['sdss_fits']
        assert sha(p) == src['npz_sha256'] and sha(fp) == src['sdss_sha256']
        a = nr.read_fits(fp, 'SDSS', apply_mask=src['sdss_pixel_mask_applied'])
        with np.load(p) as z: b = nr.prepare(z['wave'], z['B_flux'], z['B_ivar'])
        return {'A': a, 'B': b}, 'SDSS/DESI'
    else: raise ValueError(kind)
    for pixel in job.get('pixel_repairs', []): ivar[pixel['pixel']] = 0
    return {'single': nr.prepare(wave, flux, ivar)}, 'DESI'


def store_image(arr, key, survey, shared=None):
    tmp = GEN/'render/tmp'/f'{key}.png'
    meta = nr.render(arr, tmp, survey=survey, ylim=shared)
    digest = sha(tmp); dest = ROOT/'data/images'/digest[:2]/f'{digest}.png'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists(): assert sha(dest) == digest; tmp.unlink()
    else: tmp.replace(dest)
    return {'image': str(dest.relative_to(ROOT)), 'sha256': digest, 'plot': meta}


def render_job(job):
    arrays, survey = load_job(job)
    shared = None
    if len(arrays) == 2:
        bb = [nr.bounds(a)[0] for a in arrays.values()]
        shared = [min(a[0] for a in bb), max(a[1] for a in bb)]
    produced = {epoch: store_image(arr, hashlib.sha256(job['key'].encode()).hexdigest()[:24]+epoch,
                                 survey, shared) for epoch, arr in arrays.items()}
    return [{'old': old, **produced[epoch], 'source': job['source'], 'kind': job['kind'],
             'epoch': epoch, 'pixel_repairs': job.get('pixel_repairs', [])}
            for old, epoch in job['images'].items()]


def render_existing(limit=None):
    plan = make_plan()
    assert plan['renderer_sha256'] == sha(ROOT/'code/spectral_llm/spectral_llm/data/native_rendering.py')
    out = GEN/'render/image_map.jsonl'; done = {r['old'] for r in jsonl(out)}
    jobs = [j for j in plan['jobs'] if not set(j['images']) <= done]
    if limit: jobs = jobs[:limit]
    start = time.time(); errors = []
    with ProcessPoolExecutor(CFG['render_workers']) as pool:
        tasks = {pool.submit(render_job, j): j for j in jobs}
        for n, future in enumerate(as_completed(tasks), 1):
            try:
                for r in future.result(): append(out, r); done.add(r['old'])
            except Exception as exc: errors.append({'key': tasks[future]['key'], 'error': repr(exc)})
            if n % 100 == 0 or n == len(jobs):
                write(GEN/'render/status.json', {'completed': len(done), 'total': plan['images'],
                      'seconds': time.time()-start, 'errors': errors})
                print('Native images', len(done), '/', plan['images'], 'errors', len(errors), flush=True)
    write(GEN/'render/errors.json', errors)
    assert not errors, errors[:3]


def export_existing():
    import re
    plan = make_plan(); mapping = {r['old']: r for r in jsonl(GEN/'render/image_map.jsonl')}
    assert len(mapping) == plan['images']
    for p, h in plan['source_sha256'].items(): assert sha(ROOT/p) == h
    # Display-marker instructions no longer apply to the new images. This is a
    # prompt convention update, not an edit of an original generated answer.
    marker = re.compile(r'[^.!?\n]*(?:[Tt]riangles?|[Pp]lot-border)[^.!?\n]*[.!?]?')
    for pair in plan['datasets']:
        src, dst = ROOT/pair['source'], ROOT/pair['destination']; files = []; used = set()
        for name in ['train.json', 'val.json', 'test_joint.json', 'extension_test_inputs.json',
                     'test_labels.json', 'extension_test_labels.json']:
            if not (src/name).exists(): continue
            rows = copy.deepcopy(read(src/name))
            if name not in ('test_labels.json', 'extension_test_labels.json'):
                for row in rows:
                    if row.get('image'): row['image'] = mapping[row['image']]['image']
                    if row.get('images'): row['images'] = [mapping[p]['image'] for p in row['images']]
                    for messages in [row.get('messages', []), row.get('first_messages', [])]:
                        for message in messages:
                            if message['role'] == 'system': message['content'] = marker.sub('', message['content']).strip()
                    used.update(images(row))
            write(dst/name, rows); files.append(name)
        manifest = [{'image': p, 'sha256': Path(p).stem} for p in sorted(used)]
        if (dst/'test_joint.json').exists():
            manifest = [{'target_id': r['target_id'], 'image': r['image'], 'sha256': Path(r['image']).stem}
                        for r in read(dst/'test_joint.json') if r.get('image')]
        write(dst/'image_manifest.json', manifest); files.append('image_manifest.json')
        if (dst/'extension_test_inputs.json').exists():
            write(dst/'image_hashes.json', {p: Path(p).stem for p in used}); files.append('image_hashes.json')
        write(dst/'report.json', {'complete': True, 'passed': True, 'render_policy': nr.POLICY,
              'source_directory': pair['source'], 'reference_labels_unchanged': True,
              'file_sha256': {n: sha(dst/n) for n in files}})
    write(GEN/'render/verification.json', {'passed': True, 'images': len(mapping),
          'native_coordinates': True, 'native_flux': True, 'markers': False,
          'historical_sources_unchanged': True, 'renderer_sha256': plan['renderer_sha256']})
