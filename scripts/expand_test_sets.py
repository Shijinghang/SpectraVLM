#!/usr/bin/env python3
"""Add disjoint LAMOST/SDSS holdouts while preserving every v1 test record.

No teacher requests, training, evaluation or prediction-dependent selection.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __name__=='__main__':
    os.environ['SPECTRA_MULTISURVEY_CONFIG']='configs/test_expansion_v1.json'
from project_utils import ROOT,read,write,sha
from multisurvey.common import CFG,GEN,RAW,TEST,images,frozen_write,stable,status

CFG=read(ROOT/'configs/test_expansion_v1.json')
GEN=ROOT/CFG['generation_root']
RAW=ROOT/CFG['raw_root']
TEST=ROOT/CFG['test_output']
BASE=ROOT/CFG['source_test']
PARENT=ROOT/CFG['parent_generation']
INCREMENT=ROOT/CFG['training_increment_generation']
TRAIN=ROOT/CFG['source_train']


def state(stage,**extra):
    write(GEN/'workflow_status.json',{'stage':stage,'updated_unix':time.time(),**extra})


def protect():
    paths=list(BASE.rglob('*.json'))
    paths += [TRAIN/n for n in ('train.json','val.json','report.json','image_manifest.json')]
    paths += [INCREMENT/'selection/train.json',INCREMENT/'selection/reserved_test.json',
              ROOT/'configs/test_expansion_v1.json',ROOT/'code/spectral_llm/spectral_llm/data/native_rendering.py']
    frozen_write(GEN/'protected_sources.json',{str(p.relative_to(ROOT)):sha(p) for p in paths})


def prepare():
    protect()
    previous=read(PARENT/'selection/existing_positions.json')
    previous += read(PARENT/'selection/lamost.json')+read(PARENT/'selection/sdss.json')
    previous += read(INCREMENT/'selection/train.json')
    have={str(r['target_id']) for r in previous}
    needed={str(r['target_id']) for split in ('train','val') for r in read(TRAIN/f'{split}.json')}
    for name in ('lamost_spectrum','sdss_spectrum','final_spectrum'):
        needed.update(str(r['target_id']) for r in read(BASE/name/'test_joint.json'))
    needed.update(str(r['target_id']) for r in read(BASE/'extensions/extension_test_inputs.json'))
    assert needed<=have, f'Missing positions for existing objects: {sorted(needed-have)[:10]}'
    frozen_write(GEN/'selection/existing_positions.json',previous)
    reserved=read(INCREMENT/'selection/reserved_test.json')
    assert len(reserved)==8001 and all(r['split']=='test' for r in reserved)
    # Every new LAMOST object also receives catalog queries for paired input
    # comparisons. No teacher explanation or target is put in the student input.
    lamost=[{**r,'catalog_modality':'both'} for r in reserved]
    frozen_write(GEN/'selection/lamost.json',lamost)
    verify_selection(require_sdss=False)


def verify_selection(require_sdss=True):
    import numpy as np
    from scipy.spatial import cKDTree
    from multisurvey.acquisition import xyz
    prior=read(GEN/'selection/existing_positions.json')
    lamost=read(GEN/'selection/lamost.json')
    sdss=read(GEN/'selection/sdss.json') if require_sdss else []
    def coords(rows):return xyz(np.array([r['ra'] for r in rows]),np.array([r['dec'] for r in rows]))
    radius=2*np.sin(np.radians(CFG['exclusion_arcsec']/3600)/2)
    new=lamost+sdss
    assert len({r['target_id'] for r in new})==len(new)
    nearest,_=cKDTree(coords(prior)).query(coords(new),workers=4)
    assert nearest.min()>radius,'New test objects intersect prior data'
    if sdss:
        d,_=cKDTree(coords(lamost)).query(coords(sdss),workers=4)
        assert d.min()>radius,'New SDSS duplicates reserved LAMOST objects'
    pairs=cKDTree(coords(new)).query_pairs(2*np.sin(np.radians(CFG['duplicate_arcsec']/3600)/2))
    assert not pairs, f'Duplicate test objects: {list(pairs)[:5]}'
    train_uids={str(r['uid']) for r in read(INCREMENT/'selection/train.json')}
    prior_lamost=read(PARENT/'selection/lamost.json')
    train_uids.update(str(r['uid']) for r in prior_lamost)
    assert not train_uids & {str(r['uid']) for r in lamost}
    gaia=lambda rows:{str(r.get('gaia_source_id')) for r in rows
                      if str(r.get('gaia_source_id','')).isdigit() and int(r['gaia_source_id'])>0}
    assert not gaia(lamost) & gaia(prior_lamost+read(INCREMENT/'selection/train.json'))
    write(GEN/'selection/verification.json',{'passed':True,'new_LAMOST':len(lamost),'new_SDSS':len(sdss),
          'prior_exclusion_arcsec':CFG['exclusion_arcsec'],'new_cross_survey_exclusion_arcsec':CFG['exclusion_arcsec'],
          'new_duplicate_pairs_within_1_arcsec':0,'LAMOST_uid_overlap':0,'available_LAMOST_gaia_overlap':0,
          'scope':'SDSS identity checks use spectrum identifiers and positions; no Gaia completeness is assumed.'})


def select_sdss():
    from multisurvey.acquisition import select_sdss as select
    rows=select();verify_selection()
    source_hash={str(p):sha(p) for p in [Path(CFG['sdss_catalog']),Path(CFG['dr16q_catalog'])]}
    write(GEN/'selection/sdss_report.json',{'objects':len(rows),'classes':dict(Counter(r['class'] for r in rows)),
          'seed':CFG['seed'],'catalog_sha256':source_hash,'reference_policy':CFG['reference_policy'],
          'criteria':read(PARENT/'selection/sdss_report.json')['policy'],'metadata':'selection/sdss_metadata/'})


def acquire_lamost():
    from multisurvey.acquisition import download
    download('LAMOST')


def acquire_sdss():
    from multisurvey.acquisition import download
    download('SDSS')


def catalog():
    from multisurvey import catalog as module
    module.prepare()
    associations=read(module.CAT/'existing_counterparts.json')
    for p in [PARENT/'catalog/observations.json',INCREMENT/'catalog/observations.json']:
        for row in read(p):
            for survey,m in row.get('matches',{}).items():
                if m.get('status')=='matched':
                    associations.append({'survey':survey,'source_id':str(m['source_id']),'split':row['split']})
    write(module.CAT/'existing_counterparts.json',associations)
    module.run()


def validate_view(rows,labels,sources):
    assert len(rows)==len(labels)==len(sources)
    ids=[str(r['target_id']) for r in rows]
    assert len(set(ids))==len(ids),'Duplicate object in test view'
    assert ids==[str(r['target_id']) for r in labels], 'Input/reference order differs'
    assert set(ids)=={str(r['target_id']) for r in sources}, 'Source manifest differs from inputs'
    for row,label in zip(rows,labels):
        assert row['messages'] and all(m['role'] in ('system','user') for m in row['messages']), 'Test input contains an answer'
        assert label['class'] in ('STAR','GALAXY','QSO')
        z=label['redshift']
        if label['class']=='STAR':assert z is None
        else:assert type(z) in (int,float) and math.isfinite(z) and z>0


def merge_test_view(destination,parent,increment):
    """Append new frozen records verbatim; inputs and references stay separate."""
    all_files=['test_joint.json','test_labels.json','image_manifest.json','source_manifest.json']
    merged={}
    for filename in all_files:
        old=read(parent/filename);new=read(increment/filename)
        if filename in ('test_joint.json','test_labels.json','source_manifest.json'):
            assert len({str(r['target_id']) for r in old+new})==len(old)+len(new),'Duplicate object across old/new test views'
        merged[filename]=old+new
    rows=merged['test_joint.json'];labels=merged['test_labels.json']
    validate_view(rows,labels,merged['source_manifest.json'])
    for name,value in merged.items():write(destination/name,value)
    write(destination/'membership.json',{'parent_target_ids':[str(r['target_id']) for r in read(parent/'test_joint.json')],
          'increment_target_ids':[str(r['target_id']) for r in read(increment/'test_joint.json')]})
    files=all_files+['membership.json']
    write(destination/'report.json',{'complete':True,'passed':True,'objects':len(rows),
          'parent_objects':len(read(parent/'test_joint.json')),'increment_objects':len(read(increment/'test_joint.json')),
          'render_policy':CFG['render_policy'],'input_modality':read(increment/'report.json')['input_modality'],
          'parent_records_unchanged':rows[:len(read(parent/'test_joint.json'))]==read(parent/'test_joint.json'),
          'file_sha256':{name:sha(destination/name) for name in files}})


def export():
    import numpy as np
    from PIL import Image
    from multisurvey.exporting import save_test
    protect();verify_selection()
    # Clone all untouched views, including DESI/high-z/extensions. Source assets
    # are tiny JSON references; the image files themselves are never duplicated.
    shutil.copytree(BASE,TEST,dirs_exist_ok=True)
    lamost=[r for r in read(GEN/'acquisition/LAMOST.json') if r['success']]
    sdss=[r for r in read(GEN/'acquisition/SDSS.json') if r['success']]
    observations={int(r['target_id']):r for r in read(GEN/'catalog/observations.json')}
    paired=[r for r in lamost if observations.get(int(r['source_id']),{}).get('usable')]
    save_test('increment/lamost_spectrum',lamost)
    save_test('increment/sdss_spectrum',sdss)
    for mode in ('spectrum','joint','catalog_only'):
        save_test('increment/lamost_paired_'+mode,paired,mode,observations)
    names=['lamost_spectrum','sdss_spectrum']+['lamost_paired_'+mode for mode in ('spectrum','joint','catalog_only')]
    for name in names:merge_test_view(TEST/name,BASE/name,TEST/'increment'/name)
    # Ensure all successful acquired native spectra and source-image pairs were
    # validated, including spectra whose catalog-only view has no image itself.
    for obj in lamost+sdss:
        assert sha(ROOT/obj['fits'])==obj['fits_sha256']
        assert sha(ROOT/obj['image'])==obj['sha256']==Path(obj['image']).stem
        with Image.open(ROOT/obj['image']) as im:assert im.size==(1536,512);im.verify()
    training=read(TRAIN/'train.json')+read(TRAIN/'val.json')
    train_ids={str(r['target_id']) for r in training}; train_images={p for r in training for p in images(r)}
    main={name:read(TEST/name/'test_joint.json') for name in ('final_spectrum','lamost_spectrum','sdss_spectrum')}
    test_ids=[str(r['target_id']) for rows in main.values() for r in rows]
    assert len(test_ids)==len(set(test_ids)) and not set(test_ids)&train_ids
    test_images={p for rows in main.values() for r in rows for p in images(r)}
    assert not test_images&train_images
    for mode in ('joint','catalog_only'):
        p=read(TEST/('lamost_paired_'+mode)/'test_joint.json')
        base_ids=[str(r['target_id']) for r in read(TEST/'lamost_paired_spectrum/test_joint.json')]
        assert [str(r['target_id']) for r in p]==base_ids
        assert all(bool(images(r))==(mode!='catalog_only') for r in p)
    # Test files contain student prompts only; no private labels or answers.
    for name in names:
        rows=read(TEST/name/'test_joint.json')
        assert all(m['role'] in ('system','user') for r in rows for m in r['messages'])
    stats={};edges=[0,.5,1,2,3,4,5,6,8]
    for name in names+['final_spectrum']:
        labels=read(TEST/name/'test_labels.json')
        byclass={}
        for cls in ('STAR','GALAXY','QSO'):
            z=[r['redshift'] for r in labels if r['class']==cls and r.get('redshift') is not None]
            byclass[cls]={'n':sum(r['class']==cls for r in labels),'redshift_n':len(z),
                          'redshift_histogram':np.histogram(z,bins=edges)[0].tolist(),
                          'redshift_min':min(z) if z else None,'redshift_max':max(z) if z else None}
        stats[name]={'objects':len(labels),'classes':byclass}
    failures={}
    for survey in ('LAMOST','SDSS'):
        allrows=read(GEN/f'acquisition/{survey}.json');bad=[r for r in allrows if not r['success']]
        failures[survey]={'selected':len(allrows),'failed':len(bad),'retained':len(allrows)-len(bad)}
    write(TEST/'comparison_manifest.json',{'parent':str(BASE.relative_to(ROOT)),
          'training_dataset':str(TRAIN.relative_to(ROOT)),'render_policy':CFG['render_policy'],
          'LAMOST_objects':len(main['lamost_spectrum']),'SDSS_objects':len(main['sdss_spectrum']),
          'LAMOST_paired_catalog_objects':len(read(TEST/'lamost_paired_spectrum/test_joint.json')),
          'sdss_scope':'Classification/redshift transfer only. Disjoint SDSS changing-look auxiliary training is retained.',
          'old_test_records_preserved':True,'new_labels_selected_without_model_predictions':True})
    write(TEST/'composition.json',{'views':stats,'redshift_histogram_edges':edges,
          'acquisition':failures,'main_task_unique_objects':len(test_ids),
          'catalog':read(GEN/'catalog/normalization_report.json')})
    write(TEST/'verification.json',{'passed':True,'main_task_unique_objects':len(test_ids),
          'train_validation_object_overlap':0,'train_validation_image_overlap':0,
          'new_positional_exclusion_arcsec':5,'all_new_fits_and_images_sha256_checked':True,
          'new_images_size':[1536,512],'paired_modality_ids_aligned':True,'old_sources_unchanged':True,
          'no_teacher_calls':True,'no_training_or_evaluation_started':True})
    lines=['# 扩容后的冻结测试集','','旧版记录保留；新增部分同时单独导出，未运行模型评测。','',
           '| 测试视图 | 旧对象数 | 新增对象数 | 合计 |','|---|---:|---:|---:|']
    for name in names:
        rep=read(TEST/name/'report.json')
        lines.append(f"| {name} | {rep['parent_objects']} | {rep['increment_objects']} | {rep['objects']} |")
    lines+=['','DESI、高红移与BAL／变脸测试保持原记录与标签。',
            '三类分布、红移分布及失败记录见 composition.json。目录参考不统一称人工金标。',
            '完整各视图用于最终评测；increment/用于区分新增holdout与历史已查看样本的结果。']
    (TEST/'composition.md').write_text('\n'.join(lines)+'\n')
    files={str(p.relative_to(TEST)):sha(p) for p in TEST.rglob('*.json') if p!=TEST/'report.json'}
    write(TEST/'report.json',{'complete':True,'passed':True,'main_task_unique_objects':len(test_ids),
          'LAMOST_increment':len(lamost),'SDSS_increment':len(sdss),'counts':{n:len(v) for n,v in main.items()},
          'parent':str(BASE.relative_to(ROOT)),'file_sha256':files})
    protect()


def stage(name):
    marker=GEN/'stages'/f'{name}.json'
    if marker.exists() and read(marker).get('state')=='complete':return
    log=GEN/'logs'/f'{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('ab',buffering=0) as stream:
        p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),name],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        write(marker,{'state':'running','pid':p.pid,'started_unix':time.time(),'log':str(log.relative_to(ROOT))})
        code=p.wait()
    write(marker,{'state':'complete' if code==0 else 'failed','exit_code':code,'finished_unix':time.time(),'log':str(log.relative_to(ROOT))})
    if code:raise RuntimeError(f'{name} failed; see {log.relative_to(ROOT)}')


def run():
    GEN.mkdir(parents=True,exist_ok=True)
    lock=(GEN/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        state('prepare',state='running');stage('prepare')
        state('acquisition_and_selection',state='running',
              branches=['LAMOST acquisition then catalog','SDSS selection then acquisition'])
        def lamost_chain():stage('acquire_lamost');stage('catalog')
        def sdss_chain():stage('select_sdss');stage('acquire_sdss')
        with ThreadPoolExecutor(2) as pool:
            branches=[pool.submit(lamost_chain),pool.submit(sdss_chain)]
            for future in branches:future.result()
        state('export',state='running');stage('export')
        report=read(TEST/'report.json')
        status('complete',dataset=str(TEST.relative_to(ROOT)),counts=report['counts'],
               LAMOST_increment=report['LAMOST_increment'],SDSS_increment=report['SDSS_increment'])
        state('complete',state='complete',dataset=str(TEST.relative_to(ROOT)),report=report)
    except Exception as exc:
        state('failed',state='failed',error=str(exc));raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','select_sdss','acquire_lamost','acquire_sdss','catalog','export','run','background','status'])
    args=parser.parse_args()
    if args.stage=='background':
        GEN.mkdir(parents=True,exist_ok=True);pidfile=GEN/'supervisor.pid'
        if pidfile.exists():
            proc=Path('/proc')/pidfile.read_text().strip()/'cmdline'
            if proc.exists() and b'expand_test_sets.py' in proc.read_bytes():raise SystemExit('Test expansion already running')
        env={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
        with (GEN/'supervisor.log').open('ab',buffering=0) as log:
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'run'],cwd=ROOT,env=env,
                               stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        pidfile.write_text(str(p.pid)+'\n');print(json.dumps({'pid':p.pid,'status':str((GEN/'workflow_status.json').relative_to(ROOT))}))
    elif args.stage=='status':
        for p in [GEN/'workflow_status.json']+sorted((GEN/'stages').glob('*.json')):
            if p.exists():print(str(p.relative_to(ROOT)),json.dumps(read(p),ensure_ascii=False))
    else:globals()[args.stage]()


if __name__=='__main__':main()
