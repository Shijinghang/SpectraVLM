#!/usr/bin/env python3
"""Build frozen multi-survey inputs and supervised QA without altering core data."""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from project_utils import ROOT, read, write, sha


def number(value, default=None):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (ValueError, TypeError):
        return default


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def progress(cfg, stage, **kwargs):
    out = {'stage': stage, 'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kwargs}
    write(ROOT / cfg['generation_root'] / 'status.json', out)
    print(json.dumps(out), flush=True)


def prepare(cfg):
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    root = ROOT / cfg['catalog_root']
    root.mkdir(parents=True, exist_ok=True)
    frozen = root / 'objects.json'
    if frozen.exists():
        assert read(root / 'selection.json')['config_sha256'] == stable(cfg), 'Frozen selection config changed'
        return
    references = {}
    for name in ['original', 'direct']:
        for r in read(ROOT / f'data/provenance/selection/{name}/selected_labels.json'):
            references[int(r['target_id'])] = r
    core = read(ROOT / 'data/train/core/train.json')
    validation = read(ROOT / 'data/train/core/val.json')
    tests = read(ROOT / 'data/test/desi/test_joint.json')
    test_ref = {int(r['target_id']): r for r in read(ROOT / 'data/test/desi/test_labels.json')}
    train_ids = {int(r['target_id']) for r in core}
    val_ids = {int(r['target_id']) for r in validation}
    test_ids = set(test_ref)
    assert len(train_ids) == len(core)
    assert not train_ids & val_ids and not (train_ids | val_ids) & test_ids
    refs = {**references, **test_ref}
    rng = random.Random(cfg['seed'])
    candidates = []
    for cls, count in cfg['train_counts'].items():
        pool = [r for r in core if refs[int(r['target_id'])]['class'] == cls]
        rng.shuffle(pool)
        assert len(pool) >= count
        for i, r in enumerate(pool[:count]):
            candidates.append((r, 'train', 'catalog_only' if i < cfg['catalog_only_counts'][cls] else 'joint'))
    for r in validation:
        candidates.append((r, 'validation', 'both'))
    for r in tests:
        candidates.append((r, 'test', 'both'))
    ids = [int(r['target_id']) for r, _, _ in candidates]
    cols = ['targetid', 'ra', 'dec', 'release', 'ebv', 'ref_epoch', 'pmra', 'pmdec',
            'pmra_ivar', 'pmdec_ivar', 'maskbits', 'morphtype']
    for b in ['g', 'r', 'z', 'w1', 'w2']:
        cols += [f'flux_{b}', f'flux_ivar_{b}', f'mw_transmission_{b}', f'phot_valid_{b}']
    cols += ['wisemask_w1', 'wisemask_w2']
    for b in ['g', 'r', 'z']:
        cols += [f'nobs_{b}', f'fracmasked_{b}', f'fracflux_{b}', f'allmask_{b}']
    table = ds.dataset(ROOT / 'data/catalogs/master.parquet').to_table(
        columns=cols, filter=ds.field('targetid').isin(pa.array(ids, type=pa.int64())))
    pq.write_table(table, root / 'legacy_subset.parquet', compression='zstd')
    local = {int(r['targetid']): r for r in table.to_pylist()}
    objects = []
    for row, split, modality in candidates:
        tid = int(row['target_id']); ref = refs[tid]
        cat = local.get(tid, {})
        ra, dec = number(cat.get('ra')), number(cat.get('dec'))
        if ra is None or dec is None:
            ra, dec = number(ref.get('ra')), number(ref.get('dec'))
        assert ra is not None and dec is not None, tid
        objects.append({'target_id': tid, 'split': split, 'modality': modality,
                        'class': ref['class'], 'redshift': None if ref['class'] == 'STAR' else round(float(ref['redshift']), 3),
                        'reference_redshift_full_precision': ref['redshift'],
                        'reference_source': ref['reference_source'], 'image': row['image'], 'ra': ra, 'dec': dec,
                        'ref_epoch': number(cat.get('ref_epoch')), 'pmra': number(cat.get('pmra')),
                        'pmdec': number(cat.get('pmdec')), 'pmra_ivar': number(cat.get('pmra_ivar')),
                        'pmdec_ivar': number(cat.get('pmdec_ivar'))})
    # Independent RNG so assignment can change without changing acquisition or object selection.
    rng = random.Random(cfg['seed'])
    # Assign answer style independently of object brightness, class and input survey availability.
    for cls in cfg['train_counts']:
        for modality in ['joint', 'catalog_only']:
            group = [r for r in objects if r['split'] == 'train' and r['class'] == cls and r['modality'] == modality]
            rng.shuffle(group)
            n_explain = round(len(group) * cfg['explanation_fraction'])
            for i, r in enumerate(group):
                r['answer_style'] = 'explanation' if i < n_explain else 'direct'
    write(frozen, objects)
    sources = ['data/train/core/train.json', 'data/train/core/val.json', 'data/test/desi/test_joint.json',
               'data/test/desi/test_labels.json', 'data/provenance/selection/original/selected_labels.json',
               'data/provenance/selection/direct/selected_labels.json']
    write(root / 'selection.json', {'config_sha256': stable(cfg), 'seed': cfg['seed'],
          'objects': len(objects), 'local_catalog_matches': len(local),
          'counts': dict(Counter(f"{r['split']}:{r['modality']}:{r['class']}:{r.get('answer_style', 'direct')}" for r in objects)),
          'source_sha256': {f: sha(ROOT / f) for f in sources}, 'objects_sha256': sha(frozen),
          'legacy_subset_sha256': sha(root / 'legacy_subset.parquet')})
    progress(cfg, 'selected', objects=len(objects), train=sum(r['split'] == 'train' for r in objects))


def query_position(row, survey):
    # Query at a representative epoch, then validate against each matched source's actual epoch.
    epoch = {'gaia': 2016., 'ps1': 2012., 'sdss': 2005.}[survey]
    return propagate(row, epoch)


def propagate(row, epoch):
    ra, dec = row['ra'], row['dec']
    if not (row.get('ref_epoch') and 1990 < row['ref_epoch'] < 2030 and epoch):
        return ra, dec
    # Avoid moving coordinates using unconstrained/noisy proper motions.
    if any(number(row.get(k)) is None for k in ['pmra', 'pmdec', 'pmra_ivar', 'pmdec_ivar']):
        return ra, dec
    if min(row['pmra_ivar'], row['pmdec_ivar']) <= 0:
        return ra, dec
    if max(1 / math.sqrt(row[k]) for k in ['pmra_ivar', 'pmdec_ivar']) > 10:
        return ra, dec
    dt = epoch - row['ref_epoch']
    ra += row['pmra'] * dt / (3.6e6 * max(math.cos(math.radians(dec)), 1e-4))
    dec += row['pmdec'] * dt / 3.6e6
    return ra % 360, dec


def fetch(cfg):
    import requests
    root = ROOT / cfg['catalog_root']; objects = read(root / 'objects.json')
    tasks = [(survey, i, objects[i:i + cfg['batch_size']])
             for survey in cfg['surveys'] for i in range(0, len(objects), cfg['batch_size'])]
    def one(task):
        survey, offset, rows = task
        out = root / 'raw' / survey / f'{offset:06d}.csv'
        meta = out.with_suffix('.json')
        s = io.StringIO(); w = csv.writer(s); w.writerow(['target_id', 'ra_input', 'dec_input'])
        for r in rows:
            ra, dec = query_position(r, survey); w.writerow([r['target_id'], ra, dec])
        fingerprint = stable({'input': s.getvalue(), 'catalog': cfg['surveys'][survey], 'radius': cfg['query_radius_arcsec']})
        if out.exists() and meta.exists() and read(meta).get('success'):
            audit = read(meta)
            assert audit['request_sha256'] == fingerprint and audit['response_sha256'] == sha(out)
            return audit
        out.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, cfg['fetch_attempts'] + 1):
            audit = {'survey': survey, 'offset': offset, 'requested': len(rows), 'attempt': attempt,
                     'catalog': cfg['surveys'][survey], 'request_sha256': fingerprint, 'success': False}
            started = time.monotonic()
            try:
                response = requests.post(cfg['xmatch_endpoint'], data={'request': 'xmatch', 'selection': 'all',
                    'distMaxArcsec': cfg['query_radius_arcsec'], 'RESPONSEFORMAT': 'csv',
                    'cat2': 'vizier:' + cfg['surveys'][survey], 'colRA1': 'ra_input', 'colDec1': 'dec_input'},
                    files={'cat1': ('targets.csv', s.getvalue(), 'text/csv')}, timeout=cfg['fetch_timeout_seconds'])
                audit['status_code'] = response.status_code
                response.raise_for_status()
                reader = csv.DictReader(io.StringIO(response.text))
                assert {'target_id', 'angDist'} <= set(reader.fieldnames or []), 'Unexpected service schema'
                matches = list(reader)
                input_ids = {x['target_id'] for x in rows}
                assert all(int(r['target_id']) in input_ids for r in matches)
                tmp = out.with_suffix('.tmp'); tmp.write_text(response.text); tmp.replace(out)
                audit.update(success=True, matched_rows=len(matches), response_sha256=sha(out), seconds=time.monotonic()-started)
                write(meta, audit); return audit
            except Exception as e:
                audit.update(error=f'{type(e).__name__}: {e}', seconds=time.monotonic()-started)
                write(meta, audit)
        return audit
    results = []
    with ThreadPoolExecutor(max_workers=cfg['fetch_workers']) as pool:
        futures = [pool.submit(one, t) for t in tasks]
        for future in as_completed(futures):
            results.append(future.result())
            progress(cfg, 'fetching', finished_batches=len(results), total_batches=len(tasks),
                     failed_batches=sum(not r['success'] for r in results))
    write(root / 'fetch_report.json', {'batches': results, 'complete': all(r['success'] for r in results)})
    # An unavailable service is not a non-detection; do not silently publish a reduced survey set.
    assert all(r['success'] for r in results), 'Some survey requests failed; raw successes cached, rerun fetch to resume'


def separation(ra1, dec1, ra2, dec2):
    dr = math.radians((ra2 - ra1 + 180) % 360 - 180)
    dd = math.radians(dec2 - dec1)
    v = math.sin(dd / 2) ** 2 + math.cos(math.radians(dec1)) * math.cos(math.radians(dec2)) * math.sin(dr / 2) ** 2
    return math.degrees(2 * math.asin(math.sqrt(min(1., max(0., v))))) * 3600


def choose_match(obj, candidates, survey, cfg):
    unique = {}
    for r in candidates:
        if survey == 'sdss' and number(r.get('mode')) != 1:
            continue  # Only survey-primary photometric detections, not repeat measurements.
        if survey == 'gaia':
            epoch, ra, dec = 2016., number(r.get('RAdeg')), number(r.get('DEdeg'))
            source_id = r.get('Source')
        else:
            mjd = number(r.get('Epoch' if survey == 'ps1' else 'MJD'))
            epoch = 2000 + (mjd - 51544.5) / 365.25 if mjd else None
            ra, dec = number(r.get('RAJ2000' if survey == 'ps1' else 'RA_ICRS')), number(r.get('DEJ2000' if survey == 'ps1' else 'DE_ICRS'))
            source_id = r.get('objID')
        if ra is None or dec is None or not source_id:
            continue
        tra, tdec = propagate(obj, epoch)
        dist = separation(tra, tdec, ra, dec)
        if source_id not in unique or dist < unique[source_id][0]:
            unique[source_id] = (dist, r, epoch)
    ordered = sorted(unique.values(), key=lambda x: x[0])
    if not ordered:
        return None, {'status': 'no_counterpart', 'candidates': len(candidates)}
    d, r, epoch = ordered[0]
    audit = {'status': 'matched', 'separation_arcsec': d, 'match_epoch': epoch,
             'source_id': r.get('Source' if survey == 'gaia' else 'objID'), 'candidates': len(ordered)}
    if d > cfg['accept_radius_arcsec']:
        audit['status'] = 'outside_acceptance_radius'; return None, audit
    if len(ordered) > 1 and ordered[1][0] - d < cfg['ambiguity_margin_arcsec']:
        audit['status'] = 'ambiguous'; return None, audit
    return r, audit


def make_magnitude(survey, band, method, mag, error, extinction, system, cfg, **extra):
    m, e = number(mag), number(error)
    if m is None or e is None or not -5 < m < 35 or not 0 < e <= cfg['max_magnitude_error']:
        return None
    a = number(extinction)
    return {'id': f'{survey}.{band}.{method}', 'source': 'photometry', 'survey': survey,
            'band': band, 'method': method, 'system': system, 'raw_magnitude': m,
            'magnitude': round(m - a if a is not None else m, 3), 'error': max(0.001, round(e, 3)),
            'extinction_mag': a, 'extinction_state': 'MW_full_column_corrected' if a is not None else 'observed', **extra}


def measurements(obj, local, matched, cfg):
    candidates = defaultdict(list)
    ebv = number(local.get('ebv'))
    if ebv is not None and ebv < 0:
        ebv = None
    r = matched.get('ps1')
    if r and int(number(r.get('Qual'), 0)) & 4 and not int(number(r.get('Qual'), 0)) & 128:
        # Aperture selection uses imaging morphology, never spectroscopic target labels.
        method = 'PSF' if local.get('morphtype') == 'PSF' else 'Kron'
        for b in 'grizy':
            col = b + ('mag' if method == 'PSF' else 'Kmag')
            flags = int(number(r.get(b + 'Flags'), 0))
            if not flags & 16 or flags & 4:
                continue  # Require real PS1 photometry; no synthetic magnitude substitute.
            a = cfg['extinction_coefficients']['ps1'][b] * ebv if ebv is not None else None
            m = make_magnitude('PS1', b, method, r.get(col), r.get('e_' + col), a, 'AB', cfg)
            if m:
                candidates[b].append(m)
    r = matched.get('sdss')
    if r and number(r.get('clean')) == 1 and number(r.get('Q')) == 3:
        for b in 'ugriz':
            a = cfg['extinction_coefficients']['sdss'][b] * ebv if ebv is not None else None
            m = make_magnitude('SDSS', b, 'model', r.get(b + 'mag'), r.get('e_' + b + 'mag'), a, 'SDSS_near_AB', cfg)
            if m:
                candidates[b].append(m)
    for b in ['g', 'r', 'z', 'w1', 'w2']:
        f, iv = number(local.get('flux_' + b)), number(local.get('flux_ivar_' + b))
        if not local.get('phot_valid_' + b) or f is None or iv is None or min(f, iv) <= 0:
            continue
        if b in 'grz':
            if number(local.get('nobs_' + b), 0) <= 0 or number(local.get('fracmasked_' + b), 1) >= .4:
                continue
            if number(local.get('fracflux_' + b), 99) >= 5 or number(local.get('allmask_' + b), 1) != 0:
                continue
        elif number(local.get('wisemask_' + b), 1) != 0:
            continue
        transmission = number(local.get('mw_transmission_' + b))
        a = -2.5 * math.log10(transmission) if transmission and 0 < transmission <= 1 else None
        survey = 'WISE' if b.startswith('w') else 'Legacy'
        method = 'forced' if survey == 'WISE' else 'model'
        m = make_magnitude(survey, b.upper() if survey == 'WISE' else b, method,
                           22.5 - 2.5 * math.log10(f), 2.5 / math.log(10) / (f * math.sqrt(iv)), a, 'AB', cfg,
                           legacy_release=local.get('release'))
        if m:
            candidates[b].append(m)
    # PS1 was inserted before SDSS before Legacy. Choose one measurement per filter label.
    photometry = [candidates[b][0] for b in ['u', 'g', 'r', 'i', 'z', 'y', 'w1', 'w2'] if candidates[b]]
    astrometry = []
    r = matched.get('gaia')
    if r and number(r.get('Dup')) == 0 and number(r.get('RUWE'), 99) < 1.4 and number(r.get('Solved')) in (31, 95):
        for name, col, unit in [('parallax', 'Plx', 'mas'), ('pmra', 'pmRA', 'mas/yr'), ('pmdec', 'pmDE', 'mas/yr')]:
            val, err = number(r.get(col)), number(r.get('e_' + col))
            if val is not None and err is not None and err > 0:
                astrometry.append({'id': 'GaiaDR3.' + name, 'source': 'astrometry', 'survey': 'GaiaDR3',
                    'quantity': name, 'value': round(val, 3), 'error': max(.001, round(err, 3)), 'unit': unit,
                    'ruwe': number(r['RUWE']), 'parallax_zero_point_corrected': False})
    return photometry, astrometry, dict(candidates)


def normalize(cfg):
    import pyarrow.parquet as pq
    root = ROOT / cfg['catalog_root']
    assert read(root / 'fetch_report.json')['complete']
    objects = read(root / 'objects.json')
    external_counterparts = defaultdict(set)
    if cfg.get('external_counterpart_splits'):
        for item in read(ROOT / cfg['external_counterpart_splits']):
            external_counterparts[(item['survey'], str(item['source_id']))].add(item['split'])
    local = {int(r['targetid']): r for r in pq.read_table(root / 'legacy_subset.parquet').to_pylist()}
    matched = {r['target_id']: {} for r in objects}; audits = {r['target_id']: {} for r in objects}
    for survey in cfg['surveys']:
        rows = defaultdict(list)
        for f in sorted((root / 'raw' / survey).glob('*.csv')):
            assert sha(f) == read(f.with_suffix('.json'))['response_sha256']
            with f.open() as handle:
                for row in csv.DictReader(handle):
                    rows[int(row['target_id'])].append(row)
        for obj in objects:
            tid = obj['target_id']
            match, audit = choose_match(obj, rows.get(tid, []), survey, cfg)
            if match:
                source_id = str(match.get('Source' if survey == 'gaia' else 'objID'))
                other_splits = external_counterparts.get((survey, source_id), set())
                if other_splits - {obj['split']}:
                    match = None
                    audit['status'] = 'excluded_external_split_counterpart'
            audits[tid][survey] = audit
            if match:
                matched[tid][survey] = match
    # A common external counterpart must not bridge our frozen object-level splits.
    associations = defaultdict(list)
    for obj in objects:
        for survey, match in matched[obj['target_id']].items():
            key = (survey, match.get('Source' if survey == 'gaia' else 'objID'))
            associations[key].append((obj['target_id'], obj['split']))
    conflicts = []
    for (survey, source), links in associations.items():
        if len({split for _, split in links}) > 1:
            conflicts.append({'survey': survey, 'source': source, 'links': links})
            for tid, _ in links:
                matched[tid].pop(survey, None)
                audits[tid][survey]['status'] = 'excluded_cross_split_counterpart'
    records = []
    for obj in objects:
        tid = obj['target_id']; l = local.get(tid, {})
        phot, astro, candidates = measurements(obj, l, matched[tid], cfg)
        records.append({'target_id': tid, 'split': obj['split'], 'photometry': phot, 'astrometry': astro,
                        'ebv_sfd': number(l.get('ebv')), 'legacy_release': l.get('release'),
                        'photometry_candidates': candidates, 'matches': audits[tid],
                        'usable': len(phot) >= 2})
    write(root / 'observations.json', records)
    report = {'objects': len(objects), 'usable': sum(r['usable'] for r in records),
        'band_counts': dict(Counter(len(r['photometry']) for r in records)),
        'survey_measurements': dict(Counter(m['survey'] for r in records for m in r['photometry'] + r['astrometry'])),
        'matching': {survey: dict(Counter(r['matches'][survey]['status'] for r in records)) for survey in cfg['surveys']},
        'cross_split_counterparts_excluded': conflicts,
        'complete_ugrizy': sum(set('ugrizy') <= {m['band'] for m in r['photometry']} for r in records),
        'observations_sha256': sha(root / 'observations.json'),
        'policy': 'One selected measurement per band; minimum 2 reliable photometric bands; no Gaia photometry; labels never used to choose aperture or counterpart.'}
    write(root / 'normalization_report.json', report)
    progress(cfg, 'normalized', objects=len(records), usable=report['usable'])


def catalog_text(obs):
    states = {m['extinction_state'] for m in obs['photometry']}
    mixed = len(states) > 1
    correction = ('corrected for Milky Way extinction' if states == {'MW_full_column_corrected'}
                  else 'not corrected for Milky Way extinction' if not mixed
                  else 'extinction correction indicated per band')
    lines = [f'Photometry (magnitude ± 1σ; {correction}):']
    groups = {}
    for m in obs['photometry']:
        groups.setdefault((m['survey'], m['method']), []).append(m)
    for (survey, method), measurements in groups.items():
        system = 'near-AB' if survey == 'SDSS' else 'AB'
        label = 'forced photometry' if method == 'forced' else method
        lines.append(f'{survey} {label}, {system}:')
        for m in measurements:
            suffix = (' (MW-corrected)' if m['extinction_state'] == 'MW_full_column_corrected' else ' (uncorrected)') if mixed else ''
            lines.append(f"  {m['band']}: {m['magnitude']:.3f} ± {m['error']:.3f}{suffix}")
    available = {m['band'] for m in obs['photometry']}
    missing = [b for b in ['u', 'g', 'r', 'i', 'z', 'y', 'W1', 'W2'] if b not in available]
    if missing:
        lines.append('Unavailable bands: ' + ', '.join(missing) + '.')
    if obs['astrometry']:
        lines += ['', 'Gaia DR3 astrometry:']
        labels = {'parallax': 'Parallax', 'pmra': 'Proper motion (RA × cos Dec)', 'pmdec': 'Proper motion (Dec)'}
        for m in obs['astrometry']:
            lines.append(f"  {labels[m['quantity']]}: {m['value']:.3f} ± {m['error']:.3f} {m['unit']}")
    else:
        lines += ['', 'Gaia DR3 astrometry unavailable.']
    return '\n'.join(lines)


def derived_context(obs):
    facts = []
    # Only same-survey/same-method colors, except optical-to-infrared explicitly contextualized.
    by_band = {m['band']: m for m in obs['photometry']}
    for a, b in [('u','g'), ('g','r'), ('r','i'), ('r','z'), ('i','z'), ('z','y'), ('W1','W2')]:
        if a not in by_band or b not in by_band:
            continue
        x, y = by_band[a], by_band[b]
        if x['extinction_state'] != y['extinction_state']:
            continue
        delta = round(x['magnitude'] - y['magnitude'], 3)
        facts.append({'measurement_ids': [x['id'], y['id']], 'm_first_minus_m_second': delta,
            'statistical_error': round(math.hypot(x['error'], y['error']), 3),
            'larger_fnu': x['id'] if delta < 0 else y['id'] if delta > 0 else 'equal',
            'cross_survey_or_aperture': x['survey'] != y['survey'] or x['method'] != y['method']})
    for m in obs['astrometry']:
        facts.append({'measurement_id': m['id'], 'signed_value_over_error': round(m['value'] / m['error'], 3)})
    return facts


def messages_for(obs, modality, explain):
    inp = 'the spectrum image and catalog measurements' if modality == 'joint' else 'the catalog measurements only'
    zname = 'redshift' if modality == 'joint' else 'photometric redshift'
    schema = '"class": "STAR", "GALAXY", or "QSO"; "redshift": a number rounded to three decimal places for GALAXY/QSO, or null for STAR'
    if explain:
        schema += '; "evidence": a list of objects; "reason": an English explanation'
    system = f'Use {inp}. Return only a valid JSON object with exactly {schema}. Do not use Markdown.'
    if explain:
        system += (' Each evidence object has source (spectrum, photometry, or astrometry), measurements (survey.band.method references; '
                   'empty for spectrum), feature, observed_wavelength_angstrom (number or null), and line_identification (string or null). '
                   'Astrometry references are GaiaDR3.parallax, GaiaDR3.pmra and GaiaDR3.pmdec. '
                   'For catalog evidence the wavelength and line fields are null. Empty evidence is allowed.')
        system += (' Make reason understandable without reading evidence: state the class assessment, '
                   'the strongest observational support with useful numerical anchors, and relevant uncertainty. '
                   'Summarize the argument rather than duplicating the evidence list.')
        if modality == 'catalog_only':
            system += ' Evidence and reason explain the classification only; provide the redshift value without a redshift explanation. No spectrum is available.'
        else:
            system += (' When visible features support redshift, include key line identifications, approximate observed wavelengths, '
                       'and the supported approximate redshift in reason. If they do not, acknowledge that limitation instead of inventing a derivation.')
    else:
        system += ' Do not output evidence or reason.'
    if modality == 'joint':
        system += ' Plot-border triangles indicate clipping, not spectral features.'
    question = f'Identify the object class and estimate its {zname}.'
    if modality == 'joint':
        question += ' Use the spectrum and catalog measurements.'
    if explain:
        question += (' Explain the observational basis for your classification; no redshift explanation is needed.'
                     if modality == 'catalog_only' else ' Explain your assessment using the relevant spectrum and catalog evidence.')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': catalog_text(obs) + '\n\n' + question}]


def image_manifest(rows):
    return [{'target_id': tid, 'image': path, 'sha256': Path(path).stem}
            for tid, path in sorted({(r['target_id'], r['image']) for r in rows if r.get('image')})]


def test_directory(cfg, modality):
    return ROOT / (cfg['test_root'] + ('_only' if modality == 'catalog_only' else '_joint'))


def save_dataset(directory, files, rows, **metadata):
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        write(directory / name, content)
    write(directory / 'image_manifest.json', image_manifest(rows))
    write(directory / 'report.json', {**metadata, 'file_sha256': {name: sha(directory / name) for name in files},
                                     'image_manifest_sha256': sha(directory / 'image_manifest.json')})


def build(cfg, refresh_unstarted=False):
    root = ROOT / cfg['catalog_root']; out = ROOT / cfg['generation_root']
    observations = {r['target_id']: r for r in read(root / 'observations.json')}
    objects = read(root / 'objects.json')
    teacher_prompt = (ROOT / 'prompts/catalog_teacher.txt').read_text()
    direct, jobs, validation, excluded = [], [], [], []
    tests = {'joint': [], 'catalog_only': []}; labels = []
    for obj in objects:
        obs = observations[obj['target_id']]
        if not obs['usable']:
            excluded.append({'target_id': obj['target_id'], 'split': obj['split'], 'modality': obj['modality'],
                             'reason': 'fewer_than_two_reliable_photometric_bands'})
            continue
        expected = {'class': obj['class'], 'redshift': obj['redshift']}
        for modality in ([obj['modality']] if obj['split'] == 'train' else ['joint', 'catalog_only']):
            explain = obj['split'] == 'train' and obj['answer_style'] == 'explanation'
            messages = messages_for(obs, modality, explain)
            image_path = obj['image'] if modality == 'joint' else None
            row = {'sample_id': f"{obj['target_id']}:catalog_v1:{modality}", 'target_id': obj['target_id'],
                   'task_type': 'joint', 'image': image_path, 'messages': messages}
            if obj['split'] == 'test':
                tests[modality].append(row)
                continue
            row.update(group_id=obj['target_id'], split=obj['split'], input_modality=modality,
                       answer_style='explanation' if explain else 'direct',
                       provenance={'catalog_version': cfg['version'], 'observation_sha256': stable(obs),
                                   'reference_source': obj['reference_source'], 'manual_answer_edits': 0})
            if not explain:
                row['messages'].append({'role': 'assistant', 'content': json.dumps(expected, separators=(',', ':'))})
                (direct if obj['split'] == 'train' else validation).append(row)
                continue
            context = {'student_messages': messages, 'trusted_training_targets': expected,
                       'measurement_references': {m['id']: (f"{m['survey']} {m['method']}: {m['band']}" if m['source'] == 'photometry' else m['quantity'])
                                                  for m in obs['photometry'] + obs['astrometry']},
                       'computed_facts_from_student_measurements': derived_context(obs),
                       'answer_scope': 'classification explanation only; do not explain redshift' if modality == 'catalog_only' else 'classification and redshift'}
            content = [{'type': 'text', 'text': json.dumps(context, ensure_ascii=False)}]
            if image_path:
                content.append({'type': 'image_url', 'image_url': {'sha256': Path(image_path).stem}})
            jobs.append({'sample_id': row['sample_id'], 'row': row, 'expected': expected,
                         'measurement_ids': {m['id']: m['source'] for m in obs['photometry'] + obs['astrometry']},
                         'request': {'messages': [{'role': 'system', 'content': teacher_prompt}, {'role': 'user', 'content': content}]}})
        if obj['split'] == 'test':
            labels.append({'target_id': obj['target_id'], 'class': obj['class'],
                           'redshift': obj['reference_redshift_full_precision'], 'reference_source': obj['reference_source']})
    # Ensure that rerunning preparation cannot silently invalidate paid generation.
    if (out / 'requests.json').exists():
        previous = read(out / 'requests.json')
        if stable(previous) != stable(jobs):
            assert refresh_unstarted, 'Teacher requests changed; use a new version or explicitly refresh unstarted requests'
            import fcntl
            lock = (out / '.teacher.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not list((out / 'cases').glob('*/attempt*.json')), 'Cannot replace requests after teacher calls'
            assert not list((out / 'cases').glob('*/accepted.json')), 'Cannot replace accepted teacher requests'
            write(out / 'request_format_revision.json', {'previous_sha256': sha(out / 'requests.json'),
                  'new_content_sha256': stable(jobs), 'teacher_attempts': 0,
                  'reason': 'Approved grouped photometry format; no changes to observations or supervision targets'})
    write(out / 'requests.json', jobs); write(out / 'direct.json', direct); write(out / 'validation.json', validation)
    write(out / 'excluded.json', excluded)
    for modality, rows in tests.items():
        save_dataset(test_directory(cfg, modality),
            {'test_joint.json': rows, 'test_labels.json': labels}, rows,
            input_modality=modality, objects=len(rows), source='Frozen existing DESI test objects with catalog augmentation',
            excluded_objects=[r for r in excluded if r['split'] == 'test'])
    write(out / 'build_report.json', {'direct': len(direct), 'teacher_requested': len(jobs), 'validation_rows': len(validation),
          'test_objects': len(labels), 'excluded': excluded, 'prompt_sha256': sha(ROOT / 'prompts/catalog_teacher.txt'),
          'teacher_config_sha256': sha(ROOT / cfg['teacher_config']),
          'config_sha256': stable(cfg), 'requests_sha256': sha(out / 'requests.json'),
          'counts': dict(Counter(f"{r['row']['input_modality']}:{r['expected']['class']}" for r in jobs))})
    finalize(cfg, pending=True)
    progress(cfg, 'built', direct=len(direct), teacher_requested=len(jobs), validation=len(validation), test_objects=len(labels))


def validate_teacher(parsed, job):
    import re
    assert isinstance(parsed, dict) and set(parsed) == {'class', 'redshift', 'evidence', 'reason'}, 'Output schema mismatch'
    assert parsed['class'] == job['expected']['class'], 'Class reference mismatch'
    z, refz = parsed['redshift'], job['expected']['redshift']
    if refz is None:
        assert z is None, 'STAR redshift must be null'
    else:
        assert type(z) in (int, float) and math.isfinite(z) and abs(z - refz) < 1e-8, 'Redshift reference mismatch'
    assert isinstance(parsed['reason'], str) and len(parsed['reason'].strip()) >= 15, 'Missing reason'
    assert not re.search(r'[\u4e00-\u9fff]', parsed['reason']), 'Answer must be English'
    assert isinstance(parsed['evidence'], list), 'Evidence must be a list'
    only_catalog = job['row']['input_modality'] == 'catalog_only'
    for e in parsed['evidence']:
        assert isinstance(e, dict) and set(e) == {'source', 'measurements', 'feature', 'observed_wavelength_angstrom', 'line_identification'}, 'Evidence schema'
        assert e['source'] in {'spectrum', 'photometry', 'astrometry'}, 'Unknown evidence source'
        assert isinstance(e['feature'], str) and e['feature'].strip(), 'Empty feature'
        assert isinstance(e['measurements'], list), 'Measurement references must be a list'
        if e['source'] == 'spectrum':
            assert not only_catalog, 'Spectrum evidence in catalog-only answer'
            assert not e['measurements'], 'Spectrum evidence must not cite catalog IDs'
            w = e['observed_wavelength_angstrom']
            assert w is None or (type(w) in (int, float) and 3600 <= w <= 9824), 'Wavelength outside spectrum'
            assert e['line_identification'] is None or isinstance(e['line_identification'], str)
        else:
            assert e['measurements'], 'Catalog evidence must cite supplied measurements'
            assert all(isinstance(k, str) and job['measurement_ids'].get(k) == e['source'] for k in e['measurements']), 'Unsupported measurement ID'
            assert e['observed_wavelength_angstrom'] is None and e['line_identification'] is None, 'Catalog evidence cannot identify spectral lines'
    if only_catalog:
        text = parsed['reason'] + ' ' + ' '.join(e['feature'] for e in parsed['evidence'])
        assert not re.search(r'\b(?:observed|visible|detected|measured)\s+(?:broad\s+|narrow\s+)?(?:emission|absorption)\s+lines?\b', text, re.I), 'Claimed spectral detection without image'
        # Wording may say that redshift is not explained; forbid numerical redshift derivations.
        for match in re.finditer(r'\b(?:redshift|z\s*=)\s*(?:of|is|near|about|approximately|=|:)?\s*\d', text, re.I):
            # The z in an optical color such as r-z = 0.4 is not redshift.
            if match.group().lower().startswith('z') and re.search(r'[A-Za-z]\s*[-−–]\s*$', text[:match.start()]):
                continue
            raise AssertionError('Catalog-only redshift explanation')
    return True


def teacher(cfg):
    import base64
    import copy
    import fcntl
    import threading
    import requests
    from generate_qa import key, Limiter
    out = ROOT / cfg['generation_root']; jobs = read(out / 'requests.json')
    api = read(ROOT / cfg['teacher_config'])
    if api.get('fallback'):
        from catalog_teacher import run
        import sys
        return run(cfg, api, sys.modules[__name__])
    try:
        secret = key(api)
    except RuntimeError:
        progress(cfg, 'blocked_missing_credential', credential_variable=api['credential_variable'],
                 requested=len(jobs), api_calls_started=0)
        raise
    lock = (out / '.teacher.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    limiter = Limiter(api['requests_per_minute']); stopped = threading.Event()
    progress(cfg, 'teacher_generation', requested=len(jobs), workers=api['workers'], requests_per_minute=api['requests_per_minute'])
    def one(job):
        case = out / 'cases' / hashlib.sha256(job['sample_id'].encode()).hexdigest()[:20]
        jobhash = stable(job)
        if (case / 'accepted.json').exists():
            r = read(case / 'accepted.json'); assert r['provenance']['teacher_job_sha256'] == jobhash
            validate_teacher(json.loads(r['messages'][-1]['content']), job)
            return 'accepted'
        if (case / 'failed.json').exists():
            assert read(case / 'failed.json')['job_sha256'] == jobhash
            return 'failed'
        if stopped.is_set():
            return 'pending'
        write(case / 'input.json', job)
        payload = copy.deepcopy(job['request'])
        payload.update(model=api['model'], stream=False, max_completion_tokens=api['max_completion_tokens'])
        for message in payload['messages']:
            if not isinstance(message['content'], list):
                continue
            for block in message['content']:
                if block['type'] == 'image_url':
                    p = ROOT / job['row']['image']; assert sha(p) == block['image_url']['sha256']
                    block['image_url'] = {'url': 'data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode()}
        for attempt in range(1, api['max_attempts'] + 1):
            prior = case / f'attempt{attempt}.json'
            if prior.exists():
                old = read(prior)
                if old.get('accepted'):
                    # Crash recovery between saving raw response and exporting the row.
                    raw = old['response']['choices'][0]['message']['content']
                    validate_teacher(json.loads(raw), job)
                    result = copy.deepcopy(job['row']); result['messages'].append({'role': 'assistant', 'content': raw})
                    result['provenance'].update(teacher_job_sha256=jobhash, raw_response=str(prior.relative_to(ROOT)), teacher_model=api['model'])
                    write(case / 'accepted.json', result); return 'accepted'
                if not old.get('service_blocked'):
                    continue
            if stopped.is_set():
                return 'pending'
            limiter.wait()
            if stopped.is_set():
                return 'pending'
            audit = {'attempt': attempt, 'started_unix': time.time(), 'job_sha256': jobhash, 'accepted': False}
            try:
                response = requests.post(api['endpoint'], headers={'Authorization': 'Bearer ' + secret}, json=payload, timeout=api['timeout_seconds'])
                audit.update(status_code=response.status_code, response_text=response.text)
                if response.status_code in (401, 402, 403):
                    audit.update(service_blocked=True, error='Service authorization or credit error; queue paused')
                    write(prior, audit); stopped.set(); return 'pending'
                response.raise_for_status(); body = response.json(); audit['response'] = body
                assert body['choices'][0].get('finish_reason') != 'length', 'Truncated teacher answer'
                raw = body['choices'][0]['message']['content']; parsed = json.loads(raw)
                validate_teacher(parsed, job)
                audit.update(accepted=True, finished_unix=time.time()); write(prior, audit)
                row = copy.deepcopy(job['row']); row['messages'].append({'role': 'assistant', 'content': raw})
                row['provenance'].update(teacher_job_sha256=jobhash, raw_response=str(prior.relative_to(ROOT)), teacher_model=api['model'],
                    validation='Schema, trusted targets, evidence references and modality constraints; not independent scientific certification')
                write(case / 'accepted.json', row); return 'accepted'
            except Exception as e:
                audit.update(error=str(e).replace(secret, '[REDACTED]'), finished_unix=time.time())
                write(prior, audit)
        write(case / 'failed.json', {'sample_id': job['sample_id'], 'job_sha256': jobhash, 'policy': 'discard after one retry'})
        return 'failed'
    counts = Counter()
    # Deterministically interleave classes/modalities so early outputs are representative.
    random.Random(cfg['seed']).shuffle(jobs)
    with ThreadPoolExecutor(max_workers=api['workers']) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for future in as_completed(futures):
            counts[future.result()] += 1
            if sum(counts.values()) % 10 == 0 or sum(counts.values()) == len(jobs):
                progress(cfg, 'teacher_generation', requested=len(jobs), finished=sum(counts.values()), **dict(counts))
            if sum(counts.values()) % 200 == 0:
                finalize(cfg, pending=True)
    write(out / 'teacher_report.json', {'requested': len(jobs), **dict(counts), 'complete': not stopped.is_set() and not counts['pending']})
    if stopped.is_set():
        finalize(cfg, pending=True)
        progress(cfg, 'blocked_by_teacher_service', **dict(counts))
        raise RuntimeError('Teacher service unavailable; remaining requests preserved for resumption')


def finalize(cfg, pending=False):
    out = ROOT / cfg['generation_root']; jobs = read(out / 'requests.json')
    rows = read(out / 'direct.json'); validation = read(out / 'validation.json')
    n_pending = 0; failed = []; accepted = []
    for job in jobs:
        case = out / 'cases' / hashlib.sha256(job['sample_id'].encode()).hexdigest()[:20]
        if (case / 'accepted.json').exists():
            r = read(case / 'accepted.json'); validate_teacher(json.loads(r['messages'][-1]['content']), job)
            assert r['provenance']['teacher_job_sha256'] == stable(job)
            rows.append(r); accepted.append(r)
        elif (case / 'failed.json').exists():
            failed.append(job['sample_id'])
        else:
            n_pending += 1
    random.Random(cfg['seed']).shuffle(rows)
    assert len({r['sample_id'] for r in rows}) == len(rows)
    assert len({r['target_id'] for r in rows}) == len(rows), 'One new training QA per object'
    train_ids = {r['target_id'] for r in rows}; val_ids = {r['target_id'] for r in validation}
    test_ids = {r['target_id'] for r in read(test_directory(cfg, 'joint') / 'test_joint.json')}
    assert not train_ids & val_ids and not (train_ids | val_ids) & test_ids
    report = {'complete': n_pending == 0 and not pending, 'training_rows': len(rows), 'validation_rows': len(validation),
        'teacher_accepted': len(accepted), 'teacher_failed': len(failed), 'teacher_pending': n_pending,
        'counts': dict(Counter(f"{r['input_modality']}:{json.loads(r['messages'][-1]['content'])['class']}:{r['answer_style']}" for r in rows)),
        'failed_samples': failed, 'manual_answer_edits': 0, 'train_validation_test_overlap': 0,
        'config_sha256': stable(cfg), 'build_report': str((out / 'build_report.json').relative_to(ROOT)),
        'note': 'Additional training data only; retain existing pure-spectrum core and extension datasets separately.'}
    save_dataset(ROOT / cfg['training_root'], {'train.json': rows, 'val.json': validation}, rows + validation, **report)
    # Show raw accepted answers and paired direct examples. No hand correction or cherry-picked replacement.
    examples = []; seen = Counter()
    for r in accepted + rows:
        cls = json.loads(r['messages'][-1]['content'])['class']
        group = (r['input_modality'], cls, r['answer_style'])
        if seen[group] < 1:
            examples.append(r); seen[group] += 1
    text = ['# Catalog QA examples', '', f'Generation complete: {report["complete"]}. Teacher pending: {n_pending}.',
            'Original teacher outputs; no manual answer edits. Catalog-only reasons explain classification only.', '']
    for r in examples:
        text += [f"## {r['sample_id']} ({r['answer_style']})", '']
        if r.get('image'):
            text += [f"![Spectrum](../../../{r['image']})", '']
        for m in r['messages']:
            text += [f"**{m['role']}**", '', '```' + ('json' if m['role'] == 'assistant' else 'text'), m['content'], '```', '']
    (ROOT / cfg['training_root'] / 'showcase.md').write_text('\n'.join(text))
    write(out / 'final_report.json', report)
    if not pending:
        assert not n_pending, 'Generation still pending; report saved without claiming completion'
        progress(cfg, 'completed', training_rows=len(rows), teacher_accepted=len(accepted), teacher_failed=len(failed), validation_rows=len(validation))


def direct(cfg):
    """Publish the finished deterministic subset without invoking a teacher API."""
    out = ROOT / cfg['generation_root']
    rows = read(out / 'direct.json'); validation = read(out / 'validation.json')
    objects = {r['target_id']: r for r in read(ROOT / cfg['catalog_root'] / 'objects.json')}
    assert len(rows) == len({r['target_id'] for r in rows})
    for row in rows + validation:
        ref = objects[row['target_id']]
        assert row['answer_style'] == 'direct' and row['split'] == ref['split']
        answer = json.loads(row['messages'][-1]['content'])
        assert answer == {'class': ref['class'], 'redshift': ref['redshift']}
    train_ids = {r['target_id'] for r in rows}; val_ids = {r['target_id'] for r in validation}
    test_ids = {r['target_id'] for r in read(test_directory(cfg, 'joint') / 'test_joint.json')}
    assert not train_ids & val_ids and not (train_ids | val_ids) & test_ids
    random.Random(cfg['seed']).shuffle(rows)
    directory = ROOT / (cfg['training_root'] + '_direct')
    save_dataset(directory, {'train.json': rows, 'val.json': validation}, rows + validation,
        complete=True, scope='Finished direct-supervision subset only; explanation generation is deferred',
        training_rows=len(rows), validation_rows=len(validation), teacher_api_calls=0,
        counts=dict(Counter(f"{r['input_modality']}:{json.loads(r['messages'][-1]['content'])['class']}" for r in rows)),
        config_sha256=stable(cfg), source_sha256={'direct.json': sha(out / 'direct.json'), 'validation.json': sha(out / 'validation.json')},
        note='These sample IDs are a subset of the full catalog dataset. Do not concatenate both exports as independent training samples.')
    examples = []; seen = set()
    for row in rows:
        group = (row['input_modality'], json.loads(row['messages'][-1]['content'])['class'])
        if group in seen:
            continue
        seen.add(group); examples.append(row)
    text = ['# Direct catalog QA examples', '', 'Completed deterministic supervision; no teacher API calls. One example per input modality and class.', '']
    for row in examples:
        text += [f"## {row['sample_id']}", '']
        if row['image']:
            text += [f"![Spectrum](../../../{row['image']})", '']
        for message in row['messages']:
            text += [f"**{message['role']}**", '', '```' + ('json' if message['role'] == 'assistant' else 'text'), message['content'], '```', '']
    (directory / 'showcase.md').write_text('\n'.join(text))
    progress(cfg, 'direct_subset_completed', direct_ready=len(rows), validation_rows=len(validation),
             teacher_generation='deferred_by_user', teacher_pending=len(read(out / 'requests.json')), teacher_api_calls=0,
             output=str(directory.relative_to(ROOT)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'fetch', 'normalize', 'build', 'direct', 'teacher', 'finalize', 'all'])
    p.add_argument('--config', default='configs/catalog_qa.json')
    p.add_argument('--refresh-unstarted-requests', action='store_true')
    args = p.parse_args(); cfg = read(ROOT / args.config)
    stages = ['prepare', 'fetch', 'normalize', 'build', 'teacher', 'finalize'] if args.stage == 'all' else [args.stage]
    for stage in stages:
        if stage == 'build':
            build(cfg, refresh_unstarted=args.refresh_unstarted_requests)
        else:
            globals()[stage](cfg)
    if args.stage == 'teacher':
        finalize(cfg)
    if args.stage in ('all', 'teacher', 'finalize'):
        import subprocess
        import sys
        analysis_python = sys.executable
        subprocess.run([analysis_python, str(ROOT / 'scripts/verify_catalog_qa.py'), '--config', args.config,
                        '--require-complete', '--tokens'], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
