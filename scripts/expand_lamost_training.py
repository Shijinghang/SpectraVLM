#!/usr/bin/env python3
"""Frozen LAMOST increment: select -> acquire -> catalog -> QA -> merged export.

No training or evaluation is started. Historical corpora and tests are read-only.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import copy
import fcntl
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import time

if __name__ == '__main__':
    os.environ['SPECTRA_MULTISURVEY_CONFIG'] = 'configs/lamost_expansion_v1.json'
from project_utils import ROOT, read, write, sha
from multisurvey.common import CFG, GEN, RAW, TRAIN, CLASSES, clean, stable, status, images, student_system, frozen_write

# Keep this entry point's recipe explicit when imported by an audit/test process
# that has already imported the parent multisurvey modules.
CFG = read(ROOT / 'configs/lamost_expansion_v1.json')
GEN = ROOT / CFG['generation_root']
RAW = ROOT / CFG['raw_root']
TRAIN = ROOT / CFG['train_output']
PRIOR = ROOT / CFG['prior_generation_root']
BASE = ROOT / CFG['source_train']


def checkpoint(stage, **extra):
    write(GEN / 'workflow_status.json', {'stage': stage, 'updated_unix': time.time(), **extra})


def frozen_sources():
    paths = [BASE / n for n in ('train.json', 'val.json', 'report.json', 'image_manifest.json')]
    for p in (ROOT / CFG['test_output']).rglob('*.json'):
        if p.name in ('test_joint.json', 'test_labels.json', 'extension_test_inputs.json', 'extension_test_labels.json'):
            paths.append(p)
    paths += [ROOT / 'configs/lamost_expansion_v1.json', ROOT / CFG['teacher_config'],
              ROOT / CFG['teacher_prompt'], ROOT / CFG['review_prompt'],
              ROOT / 'code/spectral_llm/spectral_llm/data/native_rendering.py']
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    frozen_write(GEN / 'frozen_sources.json', hashes)
    return hashes


def prior_universe():
    """Current corpus plus every prior selected candidate, including failed FITS."""
    rows = read(PRIOR / 'selection/existing_positions.json')
    rows += read(PRIOR / 'selection/lamost.json') + read(PRIOR / 'selection/sdss.json')
    have = {str(r['target_id']) for r in rows}
    needed = {str(r['target_id']) for s in ('train', 'val') for r in read(BASE / f'{s}.json')}
    assert needed <= have, f'Current objects lack exclusion coordinates: {sorted(needed-have)[:5]}'
    for p in [ROOT / 'data/catalogs/multisurvey_v1/observations.json',
              ROOT / 'data/catalogs/highz_multimodal_v1/observations.json',
              PRIOR / 'catalog/observations.json']:
        if p.exists():
            for r in read(p):
                if r.get('ra') is not None and r.get('dec') is not None:
                    rows.append({'target_id': str(r['target_id']), 'ra': r['ra'], 'dec': r['dec'],
                                 'split': r['split']})
    return rows


def prior_gaia():
    ids = {str(r.get('gaia_source_id', '')) for r in read(PRIOR / 'selection/lamost.json')}
    for p in [ROOT / 'data/catalogs/multisurvey_v1/observations.json',
              ROOT / 'data/catalogs/highz_multimodal_v1/observations.json', PRIOR / 'catalog/observations.json']:
        if p.exists():
            for r in read(p):
                m = r.get('matches', {}).get('gaia', {})
                if m.get('status') == 'matched': ids.add(str(m['source_id']))
    return {v for v in ids if v.isdigit() and int(v) > 0}


def select():
    import numpy as np
    import pandas as pd
    from scipy.spatial import cKDTree
    from multisurvey.acquisition import isolated, xyz
    if (GEN / 'selection/train.json').exists() and (GEN / 'selection/reserved_test.json').exists():
        verify_selection(); return
    frozen_sources()
    old = prior_universe(); excluded = np.array([[r['ra'], r['dec']] for r in old])
    uid_old = {str(r['uid']) for r in read(PRIOR / 'selection/lamost.json')}
    gaia_old = prior_gaia(); parts = []; counts = Counter()
    cols = ['obsid', 'uid', 'gaia_source_id', 'ra', 'dec', 'z', 'z_err', 'class', 'fibermask', 'snrg', 'snrr']
    # Inspect the entire reliable-observation pool for repeat conflicts before
    # choosing one representative observation, exactly as in the parent corpus.
    for chunk in pd.read_csv(ROOT / CFG['lamost_catalog'], usecols=cols, chunksize=400000,
                             dtype={'uid': str, 'gaia_source_id': str}):
        counts['scanned'] += len(chunk)
        chunk['class'] = chunk['class'].str.strip().str.upper()
        good = chunk['class'].isin(CLASSES) & (chunk.fibermask == 0)
        good &= np.isfinite(chunk.ra) & np.isfinite(chunk.dec) & chunk.ra.between(0, 360) & chunk.dec.between(-90, 90)
        good &= chunk.uid.notna() & chunk.uid.str.strip().ne('')
        good &= np.isfinite(chunk.snrg) & np.isfinite(chunk.snrr) & (chunk.snrg > 0) & (chunk.snrr > 0)
        good &= (chunk['class'] == 'STAR') | (np.isfinite(chunk.z) & (chunk.z > 0))
        part = chunk[good].copy(); counts['eligible_observations'] += len(part); parts.append(part)
        status('selecting_lamost_increment', **counts)
    frame = pd.concat(parts, ignore_index=True); del parts; gc.collect()
    stats = frame.groupby('uid', sort=False).agg(classes=('class', 'nunique'), zmin=('z', 'min'), zmax=('z', 'max'))
    conflicts = stats[(stats.classes > 1) | ((stats.zmin > 0) & ((stats.zmax-stats.zmin)/(1+stats.zmin) > .01))]
    frame = frame[~frame.uid.isin(conflicts.index) & ~frame.uid.isin(uid_old)].copy()
    frame['quality_snr'] = np.maximum(frame.snrg, frame.snrr)
    frame.sort_values(['quality_snr', 'obsid'], ascending=[False, True], inplace=True)
    pool = frame.drop_duplicates('uid').copy(); del frame, stats; gc.collect()
    pool = isolated(pool, excluded, CFG['exclusion_arcsec'])
    pool = pool[~pool.gaia_source_id.isin(gaia_old)].copy()
    rng = np.random.default_rng(CFG['seed'])
    pool['draw'] = rng.random(len(pool))
    counts['repeat_conflict_objects'] = len(conflicts)
    counts['eligible_unique_after_prior_exclusion'] = len(pool)
    # Retain random priority while deduplicating identities and close sky positions.
    pool.sort_values('draw', inplace=True)
    gaia = pool.gaia_source_id.fillna('').astype(str)
    has_gaia = gaia.str.fullmatch(r'[1-9][0-9]*')
    pool = pool[~(has_gaia & gaia.duplicated())].reset_index(drop=True)
    points = xyz(pool.ra.to_numpy(), pool.dec.to_numpy()); tree = cKDTree(points)
    radius = 2*np.sin(np.radians(CFG['duplicate_arcsec']/3600)/2)
    dropped = set()
    for a, b in sorted(tree.query_pairs(radius)):
        if a not in dropped: dropped.add(b)
    if dropped: pool = pool.drop(index=list(dropped)).copy()
    reserve = []
    for cls in CLASSES:
        selected = pool[pool['class'] == cls].head(CFG['reserve_test_per_class'])
        assert len(selected) == CFG['reserve_test_per_class'], f'Insufficient reserve {cls}'
        reserve += selected.to_dict('records')
    reserve_frame = pd.DataFrame(reserve)
    pool = isolated(pool, reserve_frame[['ra', 'dec']].to_numpy(), CFG['exclusion_arcsec'])
    records = []
    for cls in CLASSES:
        group = pool[pool['class'] == cls]; offset = 0
        for mode, targets in CFG['train_counts'].items():
            count = targets[cls]; part = group.iloc[offset:offset+count]; offset += count
            assert len(part) == count, f'Insufficient new training {cls}/{mode}'
            for row in part.to_dict('records'): records.append({**row, 'assigned_modality': mode})
    def convert(row, split):
        sid = str(int(row['obsid']))
        return clean({**row, 'source_id': sid, 'survey': 'LAMOST', 'target_id': 'LAMOST:' + sid,
                      'group_id': 'LAMOST:' + str(row['uid']), 'split': split,
                      'catalog_modality': row.get('assigned_modality') if row.get('assigned_modality') != 'spectrum' else None,
                      'redshift': None if row['class'] == 'STAR' else float(row['z']),
                      'reference_source': 'LAMOST_DR11_V2_GENERAL'})
    train = [convert(r, 'train') for r in records]; heldout = [convert(r, 'test') for r in reserve]
    frozen_write(GEN / 'selection/train.json', train)
    frozen_write(GEN / 'selection/reserved_test.json', heldout)
    # Compatibility manifest for source inspection; acquisition uses train only.
    frozen_write(GEN / 'selection/lamost.json', train + heldout)
    write(GEN / 'selection/report.json', {**counts, 'seed': CFG['seed'], 'training_objects': len(train),
          'reserved_test_objects': len(heldout), 'train_counts': dict(Counter(r['class']+':'+r['assigned_modality'] for r in train)),
          'catalog_sha256': sha(ROOT / CFG['lamost_catalog']), 'old_selected_failed_objects_also_excluded': True,
          'policy': 'Parent DR11 v2.0 quality/reference policy; class-balanced random draw; no model-based selection; reserve test before train.'})
    verify_selection()


def verify_selection():
    import numpy as np
    from scipy.spatial import cKDTree
    from multisurvey.acquisition import xyz
    train = read(GEN / 'selection/train.json'); reserve = read(GEN / 'selection/reserved_test.json')
    old = prior_universe(); rows = train + reserve
    def coords(rr): return xyz(np.array([r['ra'] for r in rr]), np.array([r['dec'] for r in rr]))
    threshold = 2*np.sin(np.radians(CFG['exclusion_arcsec']/3600)/2)
    assert len({r['target_id'] for r in rows}) == len(rows)
    assert len({r['group_id'] for r in rows}) == len(rows)
    assert cKDTree(coords(old)).query(coords(rows), workers=4)[0].min() > threshold
    assert cKDTree(coords(reserve)).query(coords(train), workers=4)[0].min() > threshold
    ids = [str(r['gaia_source_id']) for r in rows if str(r.get('gaia_source_id', '')).isdigit() and int(r['gaia_source_id']) > 0]
    assert len(ids) == len(set(ids)) and not set(ids) & prior_gaia()
    write(GEN / 'selection/verification.json', {'passed': True, 'new_train_objects': len(train),
          'reserved_test_objects': len(reserve), 'prior_and_test_exclusion_arcsec': CFG['exclusion_arcsec'],
          'uid_overlap': 0, 'gaia_overlap': 0, 'future_sdss_policy': 'Exclude all old and new training/validation objects before selecting the requested additional SDSS test objects.'})


def acquire():
    from multisurvey import acquisition
    records = read(GEN / 'selection/train.json'); out = []; start = time.time(); last = 0
    with ProcessPoolExecutor(CFG['render_workers'], mp_context=mp.get_context('spawn')) as renderer, \
         ThreadPoolExecutor(CFG['download_workers']) as pool:
        acquisition.IMAGE_POOL = renderer
        futures = [pool.submit(acquisition.obtain, r) for r in records]
        for n, f in enumerate(as_completed(futures), 1):
            out.append(f.result())
            if time.time()-last >= 15 or n == len(records):
                status('acquiring_increment', finished=n, total=len(records),
                       failed=sum(not r['success'] for r in out), seconds=round(time.time()-start, 1))
                last = time.time()
        acquisition.IMAGE_POOL = None
    out.sort(key=lambda r: r['target_id']); write(GEN / 'acquisition/LAMOST.json', out)


def catalog():
    from multisurvey import catalog as module
    module.prepare()
    # Include parent LAMOST associations, not just the original DESI catalogs.
    assoc = read(module.CAT / 'existing_counterparts.json')
    for r in read(PRIOR / 'catalog/observations.json'):
        for survey, m in r.get('matches', {}).items():
            if m.get('status') == 'matched':
                assoc.append({'survey': survey, 'source_id': str(m['source_id']), 'split': r['split']})
    write(module.CAT / 'existing_counterparts.json', assoc)
    module.run()


def prepare():
    import build_catalog_qa as base
    objects = [r for r in read(GEN / 'acquisition/LAMOST.json') if r['success']]
    obs = {str(r['target_id']): r for r in read(GEN / 'catalog/observations.json')}
    rng = random.Random(CFG['seed'] + 2); fallback = []
    for r in objects:
        mode = r['assigned_modality']; observation = obs.get(r['source_id'])
        if mode != 'spectrum' and not (observation and observation['usable']):
            fallback.append({'target_id': r['target_id'], 'assigned_modality': mode, 'reason': 'fewer_than_two_reliable_bands'})
            mode = 'spectrum'
        r['input_modality'] = mode
    # Independently stratify style after acquisition and catalog fallback, so a
    # missing band does not distort the supervised/explanation mix.
    for cls in CLASSES:
        for mode in ('spectrum', 'joint', 'catalog_only'):
            group = sorted([r for r in objects if r['class'] == cls and r['input_modality'] == mode], key=lambda r:r['target_id'])
            n = round(len(group)*CFG['explanation_fraction'])
            styles = ['explanation']*n + ['direct']*(len(group)-n); rng.shuffle(styles)
            for r, style in zip(group, styles): r['answer_style'] = style
    items = []
    for obj in sorted(objects, key=lambda r:r['target_id']):
        mode = obj['input_modality']; explain = obj['answer_style'] == 'explanation'
        observation = obs.get(obj['source_id']) if mode != 'spectrum' else None
        prompt = 'Identify the object class and estimate its '+('photometric redshift.' if mode == 'catalog_only' else 'redshift.')
        if explain: prompt += ' Explain the observational basis for your assessment.'
        if observation: prompt = base.catalog_text(observation)+'\n\n'+prompt
        target = {'class': obj['class'], 'redshift': None if obj['class'] == 'STAR' else round(obj['redshift'], 3)}
        row = {'sample_id': obj['target_id']+':'+mode, 'target_id': obj['target_id'], 'group_id': obj['group_id'],
               'survey': 'LAMOST', 'split': 'train', 'task_type': 'joint', 'input_modality': mode,
               'answer_style': obj['answer_style'], 'image': None if mode == 'catalog_only' else obj['image'],
               'messages': [{'role':'system','content':student_system(explain,mode)}, {'role':'user','content':prompt}],
               'provenance': {'dataset_version': CFG['version'], 'render_policy': CFG['render_policy'],
                   'reference_source': obj['reference_source'], 'reference_class': obj['class'],
                   'reference_redshift_full_precision': obj['redshift'], 'fits': obj['fits'], 'fits_sha256': obj['fits_sha256'],
                   'assigned_modality': obj['assigned_modality'], 'manual_answer_edits': 0}}
        if not explain: row['messages'].append({'role':'assistant','content':json.dumps(target,separators=(',',':'))})
        items.append({'row': row, 'targets': target, 'observation': observation, 'origin': 'new',
                      'source': {'kind':'fits','source':{'fits':obj['fits'],'survey':'LAMOST','sha256':obj['fits_sha256']},'epoch':'single'}})
    frozen_write(GEN / 'qa/items.json', items)
    write(GEN / 'qa/catalog_fallback.json', fallback)
    direct = [i['row'] for i in items if i['row']['answer_style'] == 'direct']
    write(GEN / 'qa/direct_rows.json', direct)
    write(GEN / 'qa/preparation_report.json', {'objects':len(items),'direct':len(direct),
          'explanation':len(items)-len(direct),'catalog_to_spectrum':len(fallback),
          'counts':dict(Counter(i['targets']['class']+':'+i['row']['input_modality']+':'+i['row']['answer_style'] for i in items))})


def qa():
    from multisurvey.horizon_teacher import HorizonTeacher
    from multisurvey.qa import generation_job, review_job, attach, strict_json, student_answer
    teacher = HorizonTeacher(); items = read(GEN / 'qa/items.json')
    explain = [i for i in items if i['row']['answer_style'] == 'explanation']
    write(GEN / 'qa/protocol.json', {'provider':teacher.config,'manual_answer_edits':0,
          'generation_prompt_sha256':sha(ROOT/CFG['teacher_prompt']), 'review_prompt_sha256':sha(ROOT/CFG['review_prompt']),
          'test_objects_sent_to_teacher':0,'maximum_generation_calls_per_sample':2,
          'no_answer_regeneration_after_review':True})
    pilot = []
    for cls in CLASSES:
        for mode in ('spectrum', 'joint', 'catalog_only'):
            group = [i for i in explain if i['targets']['class'] == cls and i['row']['input_modality'] == mode]
            assert len(group) >= CFG['pilot_per_class_modality']
            pilot += group[:CFG['pilot_per_class_modality']]
    jobs = [generation_job(i) for i in pilot]; generated = teacher.batch(jobs, 'qa_pilot_generation')
    review_jobs = [review_job(i, student_answer(generated[j[0]]['content']), 'pilot')
                   for i, j in zip(pilot, jobs) if isinstance(generated[j[0]], dict)]
    checked = teacher.batch(review_jobs, 'qa_pilot_review')
    passed = sum(isinstance(v, dict) and v['content']['usable'] for v in checked.values())
    pilot_rejected = {i['row']['sample_id'] for i in pilot
        if not isinstance(checked.get('review:pilot:'+i['row']['sample_id']), dict)
        or not checked['review:pilot:'+i['row']['sample_id']]['content']['usable']}
    write(GEN / 'qa/pilot_report.json', {'requested':len(pilot),'passed':passed,'rejected':sorted(pilot_rejected)})
    write(GEN / 'qa/pilot_rows.json', [attach(i,generated[j[0]]) for i,j in zip(pilot,jobs) if isinstance(generated[j[0]],dict)])
    assert passed >= 33, 'Pilot below 33/36: stopped before bulk generation; inspect retained raw responses'
    # Exactly the same job IDs as the pilot; cached successes consume no more calls.
    jobs = [generation_job(i) for i in explain]
    results = teacher.batch(jobs, 'qa_generation')
    accepted = [i['row'] for i in items if i['row']['answer_style'] == 'direct']; discard = []
    for item, job in zip(explain, jobs):
        sid = item['row']['sample_id']; value = results[job[0]]
        if sid in pilot_rejected: discard.append({'sample_id':sid,'reason':'pilot_major_error_or_review_failure'})
        elif isinstance(value, dict): accepted.append(attach(item,value))
        else: discard.append({'sample_id':sid,'reason':'generation_failed_after_one_retry'})
    # Fixed random stratified inspection, independent request with actual images.
    # A failed review discards that answer; it never creates a third generation call.
    byid = {i['row']['sample_id']:i for i in items}; audit_rows = []; rng = random.Random(CFG['seed']+3)
    for cls in CLASSES:
        for mode in ('spectrum','joint','catalog_only'):
            group = [r for r in accepted if r['answer_style']=='explanation' and byid[r['sample_id']]['targets']['class']==cls and r['input_modality']==mode]
            rng.shuffle(group); audit_rows += group[:CFG['review_per_class_modality']]
    audit_jobs = [review_job(byid[r['sample_id']], strict_json(r['messages'][-1]['content']), 'final') for r in audit_rows]
    checks = teacher.batch(audit_jobs, 'qa_final_audit'); bad = set(); strata = defaultdict(lambda:[0,0])
    for row, job in zip(audit_rows,audit_jobs):
        result = checks[job[0]]; item=byid[row['sample_id']]; group=(item['targets']['class'],row['input_modality'])
        strata[group][0] += 1
        if not isinstance(result,dict) or not result['content']['usable']:
            bad.add(row['sample_id']); strata[group][1] += 1
    # A stratum with >5% flagged audits is checked fully. Do not regenerate or
    # manually repair any answer; this preserves the requested retry bound.
    flagged = {group for group,(n,k) in strata.items() if k/n > .05}
    audited_ids = {r['sample_id'] for r in audit_rows}
    expanded = [r for r in accepted if r['answer_style']=='explanation' and r['sample_id'] not in audited_ids
                and (byid[r['sample_id']]['targets']['class'],r['input_modality']) in flagged]
    extra_jobs = [review_job(byid[r['sample_id']],strict_json(r['messages'][-1]['content']),'flagged_stratum') for r in expanded]
    if extra_jobs:
        extra = teacher.batch(extra_jobs,'qa_flagged_strata_review')
        for row,job in zip(expanded,extra_jobs):
            value=extra[job[0]]
            if not isinstance(value,dict) or not value['content']['usable']:bad.add(row['sample_id'])
    discard += [{'sample_id':sid,'reason':'independent_review_major_error_or_failure'} for sid in sorted(bad)]
    accepted = [r for r in accepted if r['sample_id'] not in bad]
    write(GEN/'qa/accepted_rows.json',accepted); write(GEN/'qa/discarded.json',discard)
    write(GEN/'qa/quality_report.json',{'complete':True,'requested':len(items),'accepted':len(accepted),'discarded':len(discard),
          'pilot_passed':passed,'stratified_audit_n':len(audit_rows),'additional_reviews':len(expanded),
          'flagged_strata': [list(g) for g in sorted(flagged)],'manual_answer_edits':0,
          'maximum_generation_attempts_per_sample':2,'review_cannot_change_reference_labels':True,
          'review_limit':'Program and independent model checks do not certify every scientific statement.'})


def distribution(rows):
    import numpy as np
    from multisurvey.qa import strict_json
    count=Counter(); labels={}; zs={}
    for r in rows:
        answer=strict_json(r['messages'][-1]['content'])
        cls=r.get('provenance',{}).get('reference_class',answer.get('class','QSO'))
        count[(r['survey'],r['split'],cls,r['input_modality'],r['task_type'],r['answer_style'])]+=1
        labels[str(r['group_id'])]=cls
        if type(answer.get('redshift')) in (int,float):zs[str(r['group_id'])]=answer['redshift']
    edges=[0,.5,1,2,3,4,5,6,8]
    return {'qa_rows':len(rows),'unique_objects':len(labels),'classes_unique_objects':dict(Counter(labels.values())),
            'unique_images':len({p for r in rows for p in images(r)}),
            'counts':[dict(zip(['survey','split','class','modality','task','answer_style'],k),qa_rows=n) for k,n in sorted(count.items())],
            'redshift_unique_objects':len(zs),'redshift_histogram_edges':edges,
            'redshift_unique_object_histogram':np.histogram(list(zs.values()),bins=edges)[0].tolist()}


def export():
    from PIL import Image
    from multisurvey.qa import strict_json, validate_answer, conservative_tokens, visual_context
    verify_selection(); frozen_sources()
    assert read(GEN/'qa/quality_report.json')['complete']
    rows=read(GEN/'qa/accepted_rows.json'); items={i['row']['sample_id']:i for i in read(GEN/'qa/items.json')}
    oldtrain=read(BASE/'train.json'); val=read(BASE/'val.json')
    assert len(rows)==len({r['target_id'] for r in rows})==len({r['group_id'] for r in rows})
    existing_ids={str(r['target_id']) for r in oldtrain+val}
    assert not existing_ids & {str(r['target_id']) for r in rows}
    assert not {r['sample_id'] for r in rows} & {r['sample_id'] for r in oldtrain+val}
    selected={r['target_id']:r for r in read(GEN/'acquisition/LAMOST.json') if r['success']}
    refs=[]; lengths=[]
    for r in rows:
        item=items[r['sample_id']]; answer=strict_json(r['messages'][-1]['content'])
        if r['answer_style']=='explanation':
            item['visual']=visual_context(item)
            validate_answer(answer,item)
        else:assert answer==item['targets'] and set(answer)=={'class','redshift'}
        assert bool(images(r)) == (r['input_modality']!='catalog_only')
        lengths.append(conservative_tokens(r,answer)); assert lengths[-1]<=4096
        for p in images(r):
            assert sha(ROOT/p)==Path(p).stem
            with Image.open(ROOT/p) as im:assert im.size==(1536,512);im.verify()
            obj=selected[r['target_id']]
            assert sha(ROOT/obj['fits'])==obj['fits_sha256']
            refs.append({'image':p,'sha256':Path(p).stem,'source':{'fits':obj['fits'],'sha256':obj['fits_sha256']},
                         'source_identity':obj['fits'],'epoch':'single'})
    new_images={p for r in rows for p in images(r)}
    old_images={p for r in oldtrain+val for p in images(r)}
    for p in (ROOT/CFG['test_output']).rglob('*.json'):
        if p.name in ('test_joint.json','extension_test_inputs.json'):
            old_images.update(p for r in read(p) for p in images(r))
    assert not new_images & old_images, 'New image overlaps existing source or test images'
    merged=oldtrain+rows; random.Random(CFG['seed']+4).shuffle(merged)
    write(TRAIN/'increment.json',rows); write(TRAIN/'train.json',merged)
    # Copy the validation JSON bytes exactly, preserving its historical identity.
    (TRAIN/'val.json').write_bytes((BASE/'val.json').read_bytes())
    write(TRAIN/'image_manifest.json',read(BASE/'image_manifest.json')+refs)
    composition={'increment':distribution(rows),'train':distribution(merged),'val':distribution(val),
                 'catalog':read(GEN/'catalog/normalization_report.json')}
    write(TRAIN/'composition.json',composition)
    write(TRAIN/'source_manifest.json',[selected[r['target_id']] for r in rows])
    write(TRAIN/'provenance.json',{'parent':str(BASE.relative_to(ROOT)), 'parent_train_sha256':sha(BASE/'train.json'),
          'parent_val_sha256':sha(BASE/'val.json'),'increment_quality_report':str((GEN/'qa/quality_report.json').relative_to(ROOT)),
          'configuration':CFG,'test_objects_not_generated':True,'manual_answer_edits':0})
    write(TRAIN/'verification.json',{'passed':True,'unique_new_object_per_qa':True,'new_prior_overlap':0,
          'reserved_test_overlap':0,'all_new_answers_json_and_targets_checked':True,'all_new_images_hash_and_size_checked':True,
          'validation_bytes_unchanged':sha(TRAIN/'val.json')==sha(BASE/'val.json'),
          'maximum_conservative_context_tokens':max(lengths,default=0),'no_training_started':True})
    files=['increment.json','train.json','val.json','image_manifest.json','source_manifest.json','composition.json','provenance.json','verification.json']
    write(TRAIN/'report.json',{'complete':True,'passed':True,'training_rows':len(merged),'validation_rows':len(val),
          'increment_rows':len(rows),'unique_objects':{'train':composition['train']['unique_objects'],'val':composition['val']['unique_objects']},
          'render_policy':CFG['render_policy'],'file_sha256':{n:sha(TRAIN/n) for n in files}})
    lines=['# LAMOST训练增量','','原版本完整保留；本版本尚未用于训练。',
           f'新增 {len(rows):,} 条QA／独立对象；合并训练 {len(merged):,} 条；验证 {len(val):,} 条保持不变。','',
           '| 类别 | 输入 | 回答 | QA数 |','|---|---|---|---:|']
    for c in composition['increment']['counts']:lines.append(f"| {c['class']} | {c['modality']} | {c['answer_style']} | {c['qa_rows']} |")
    lines+=['','完整分布见 composition.json；失败和丢弃见 '+str((GEN/'qa/discarded.json').relative_to(ROOT))+'。']
    (TRAIN/'composition.md').write_text('\n'.join(lines)+'\n')
    sample=[]
    for cls in CLASSES:
        for mode in ('spectrum','joint','catalog_only'):
            group=[r for r in rows if r['provenance']['reference_class']==cls and r['input_modality']==mode and r['answer_style']=='explanation']
            if group:sample.append(sorted(group,key=lambda r:r['sample_id'])[0])
    lines=['# LAMOST新增样例','','固定按ID抽取，模型答案未人工改写。','']
    for r in sample:
        lines+=['## '+r['sample_id'],'']
        for p in images(r):lines += ['![spectrum]('+os.path.relpath(ROOT/p,TRAIN)+')','']
        for m in r['messages']:
            if m['role']!='system':lines += [m['role'],'','```'+('json' if m['role']=='assistant' else 'text'),m['content'],'```','']
    (TRAIN/'showcase.md').write_text('\n'.join(lines)+'\n')


def run():
    GEN.mkdir(parents=True,exist_ok=True)
    lock=(GEN/'.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen_sources()
    for stage in ('select','acquire','catalog','prepare','qa','export'):
        marker=GEN/'stages'/f'{stage}.json'
        if marker.exists() and read(marker).get('state')=='complete':continue
        log=GEN/'logs'/f'{stage}.log';log.parent.mkdir(parents=True,exist_ok=True)
        checkpoint(stage, state='running', log=str(log.relative_to(ROOT)))
        with log.open('ab',buffering=0) as stream:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),stage],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            write(marker,{'stage':stage,'state':'running','pid':process.pid,'started_unix':time.time(),'log':str(log.relative_to(ROOT))})
            code=process.wait()
        write(marker,{'stage':stage,'state':'complete' if code==0 else 'failed','exit_code':code,'finished_unix':time.time(),'log':str(log.relative_to(ROOT))})
        if code:
            checkpoint(stage,state='failed',log=str(log.relative_to(ROOT)),exit_code=code)
            raise SystemExit(code)
    checkpoint('complete',state='complete',dataset=str(TRAIN.relative_to(ROOT)),report=read(TRAIN/'report.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['select','acquire','catalog','prepare','qa','export','run','background','status'])
    args=parser.parse_args()
    if args.stage=='background':
        GEN.mkdir(parents=True,exist_ok=True)
        pidfile=GEN/'supervisor.pid'
        if pidfile.exists():
            pid=int(pidfile.read_text()); proc=Path(f'/proc/{pid}/cmdline')
            if proc.exists() and b'expand_lamost_training.py' in proc.read_bytes():raise SystemExit(f'Already running PID {pid}')
        env={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
        with (GEN/'supervisor.log').open('ab',buffering=0) as log:
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'run'],cwd=ROOT,env=env,
                               stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        pidfile.write_text(str(p.pid)+'\n');print(json.dumps({'pid':p.pid,'status':str((GEN/'workflow_status.json').relative_to(ROOT))}))
    elif args.stage=='status':
        for p in [GEN/'workflow_status.json',GEN/'status.json',GEN/'qa/quality_report.json',TRAIN/'report.json']:
            if p.exists():print(str(p.relative_to(ROOT)),json.dumps(read(p),ensure_ascii=False))
    else:globals()[args.stage]()


if __name__=='__main__':main()
