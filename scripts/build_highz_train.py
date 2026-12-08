#!/usr/bin/env python3
"""Build a disjoint, direct-supervision high-z augmentation without altering old splits."""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import ascii, fits
from PIL import Image
from project_utils import ROOT, read, write, sha
import build_highz_test as sources
from build_catalog_qa import save_dataset, separation

OUT=ROOT/'data/generation/highz_train_v1'
CAT=ROOT/'data/catalogs/highz_train_v1'
DEST=ROOT/'data/train/highz'
COMBINED=ROOT/'data/train/core_highz'
CAPS={'4_to_4.5':300,'4.5_to_5':10000,'5_to_5.5':10000,'5.5_to_6':10000,'6_plus':10000}


def excluded():
    ids=set()
    for path in [ROOT/'data/test/desi/test_labels.json',ROOT/'data/test/highz_spectrum/test_labels.json',
                 ROOT/'data/test/extensions/extension_test_labels.json']:
        ids.update(int(r['target_id']) for r in read(path))
    external=read(ROOT/'data/provenance/source_records/data/experiments/cross_survey_pilot_v1/sources.json')
    positions=[{'ra':r['ra'],'dec':r['dec']} for r in external]
    return ids,positions


def freeze():
    paths=list((ROOT/'data/test').glob('**/*.json'))
    paths += [ROOT/f'data/train/{group}/{split}.json' for group in ['core','extensions'] for split in ['train','val']]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    path=OUT/'protected_files.json'
    if path.exists():assert read(path)==hashes,'Protected data changed since augmentation started'
    else:write(path,hashes)


def prepare():
    freeze()
    sources.prepare(min_redshift=4,generation_root=OUT,tap_directory=sources.RAW/'tap_train')
    ids,pos=excluded()
    sources.select(generation_root=OUT,catalog_root=CAT,extra_excluded_ids=ids,
                   extra_excluded_positions=pos,target_counts=CAPS,training=True)


def export():
    freeze();objects=read(CAT/'objects.json')
    prompts=read(ROOT/'prompts/inference.json')['direct']
    rows={'train':[],'val':[]};assigned=[]
    for stratum in CAPS:
        group=sorted([r for r in objects if r['selection_stratum']==stratum],key=lambda r:sources.priority(r['target_id']))
        nv=max(1,round(len(group)*.1)) if len(group)>=10 else 0
        for i,obj in enumerate(group):
            split='val' if i<nv else 'train';tid=obj['target_id']
            row={'sample_id':f'{tid}:highz_direct_joint_v1','target_id':tid,'group_id':tid,
                 'split':'validation' if split=='val' else 'train','task_type':'joint','image':obj['image'],
                 'messages':copy.deepcopy(prompts)+[{'role':'assistant','content':json.dumps(
                     {'class':'QSO','redshift':round(obj['redshift'],3)},separators=(',',':'))}]}
            rows[split].append(row);assigned.append({**obj,'split':row['split']})
    for group in rows.values():group.sort(key=lambda r:sources.priority(r['target_id']))
    save_dataset(DEST,{'train.json':rows['train'],'val.json':rows['val']},rows['train']+rows['val'],
                 complete=True,version='highz_train_v1',supervision='Direct class/redshift targets; no generated explanation',
                 counts={k:len(v) for k,v in rows.items()},teacher_calls=0,unique_objects=len(objects))
    core_train=read(ROOT/'data/train/core/train.json');core_val=read(ROOT/'data/train/core/val.json')
    train=core_train+rows['train'];val=core_val+rows['val']
    save_dataset(COMBINED,{'train.json':train,'val.json':val},train+val,complete=True,
                 version='core_plus_highz_v1',counts={'train':len(train),'val':len(val)},
                 composition={'original_core_train':len(core_train),'additional_highz_train':len(rows['train']),
                              'original_core_val':len(core_val),'additional_highz_val':len(rows['val'])})
    write(OUT/'assigned_objects.json',assigned)
    summary={'complete':True,'candidate_caps':CAPS,'selection_seed':sources.SEED,
             'train':len(rows['train']),'validation':len(rows['val']),
             'train_strata':dict(Counter(r['selection_stratum'] for r in assigned if r['split']=='train')),
             'validation_strata':dict(Counter(r['selection_stratum'] for r in assigned if r['split']=='validation')),
             'train_z_ge_5':sum(r['redshift']>=5 and r['split']=='train' for r in assigned),
             'train_redshift_max':max(r['redshift'] for r in assigned if r['split']=='train'),
             'reference_sources':dict(Counter(r['reference_source'] for r in assigned)),
             'combined_train':len(train),'combined_validation':len(val),'teacher_calls':0,
             'test_selection_or_predictions_used_for_ranking':False,
             'reference_policy':'Same frozen DR1 QSO selection; published Yang2023 visual references additionally used for its available z>4 objects. MAIN primary good-fiber native spectra required.',
             'paper_redshift_precision_note':'Keep full catalog reference in provenance; round the training target to three decimals for schema compatibility. Published visual-fit uncertainty is typically 0.03, not 0.001.',
             'validation_policy':'Deterministic 10 percent per redshift stratum, at least one if stratum has >=10 objects. Original splits unchanged.',
             'scripts_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(sources.__file__)]}}
    write(OUT/'report.json',summary)
    import os
    lines=['# 新增高红移直接监督样例','',f"训练 {len(rows['train'])} 个，新增验证 {len(rows['val'])} 个。一对象一条联合分类/红移 QA；无教师生成或人工改写解释。",'']
    for stratum in CAPS:
        pool=[r for r in assigned if r['split']=='train' and r['selection_stratum']==stratum]
        if not pool:continue
        obj=sorted(pool,key=lambda r:sources.priority(r['target_id']))[0]
        row=next(r for r in rows['train'] if r['target_id']==obj['target_id'])
        lines += [f"## {obj['target_id']} | {stratum}",'',f"参考来源：{obj['reference_source']}；未舍入 z={obj['redshift']}。",'',
                  f"![光谱]({os.path.relpath(ROOT/obj['image'],DEST)})",'',
                  'User: '+row['messages'][-2]['content'],'','```json',row['messages'][-1]['content'],'```','']
    (DEST/'showcase.md').write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2),flush=True)


def verify():
    freeze();objects=read(OUT/'assigned_objects.json');report=read(OUT/'report.json')
    ids={r['target_id'] for r in objects};assert len(ids)==len(objects)
    used,external=excluded()
    for group in ['core','extensions']:
        for split in ['train','val']:used.update(int(r['target_id']) for r in read(ROOT/f'data/train/{group}/{split}.json'))
    assert not ids&used
    pos=sources.exclusion_positions(used,cache_dir=OUT)
    q=SkyCoord([r['ra'] for r in objects],[r['dec'] for r in objects],unit='deg')
    ref=SkyCoord(pos.ra.to_list()+[r['ra'] for r in external],pos.dec.to_list()+[r['dec'] for r in external],unit='deg')
    _,dist,_=q.match_to_catalog_sky(ref);assert np.all(dist.arcsec>=1)
    _,internal,_=q.match_to_catalog_sky(q,nthneighbor=2);assert np.all(internal.arcsec>=1)
    bad=set(__import__('pandas').read_csv(ROOT/'data/catalogs/raw/desi_dr1_calibration/affected_targets.csv').targetid)
    assert not ids&bad
    paper=ascii.read(sources.RAW/'table1.dat',format='cds',readme=str(sources.RAW/'ReadMe'))
    with fits.open(ROOT/'data/catalogs/raw/desi_dr1_qso/QSO_cat_iron_cumulative_v0.fits',memmap=True) as f, \
         fits.open(ROOT/'data/catalogs/raw/desi_dr1_zlya/qso_cat_dr1_main_dark_healpix_zlya-v0.fits',memmap=True) as fz:
        d=f[1].data;zz=fz[1].data;m=np.isin(zz['TARGETID'],list(ids))
        zlya={int(t):(float(z),int(w)) for t,z,w in zip(zz['TARGETID'][m],zz['Z'][m],zz['ZWARN'][m])}
        for r in objects:
            assert r['class']=='QSO' and np.isfinite(r['redshift']) and r['redshift']>4
            n=r['native_metadata'];assert n['SURVEY']=='main' and n['ZCAT_PRIMARY'] and n['COADD_FIBERSTATUS']==0 and n['OBJTYPE']=='TGT'
            assert separation(r['ra'],r['dec'],n['TARGET_RA'],n['TARGET_DEC'])<=1
            if r['reference_source']=='DESI_HIGHZ_YANG2023_VI':
                p=paper[r['reference_source_row']];assert float(p['z'])==r['redshift']
                assert separation(r['ra'],r['dec'],float(p['RAdeg']),float(p['DEdeg']))<=1
            else:
                p=d[r['reference_source_row']];assert int(p['TARGETID'])==r['target_id'] and p['QSO_MASKBITS']>0 and p['SURVEY']=='main' and p['COADD_FIBERSTATUS']==0
                if r['reference_source'].endswith('_ZLYA'):
                    z,w=zlya[r['target_id']];assert w==0 and z==r['redshift'] and abs(z-p['Z'])/(1+p['Z'])<=.01
                else:assert float(p['Z'])==r['redshift']
            with np.load(ROOT/r['spectrum_file']) as arrays:
                flux,ivar=arrays['flux'],arrays['ivar'];assert flux.shape==ivar.shape==(7781,)
                assert np.isfinite(flux).all() and np.isfinite(ivar).all() and (ivar>=0).all() and (ivar>0).sum()>100
            image=ROOT/r['image'];assert sha(image)==image.stem
            with Image.open(image) as im:assert im.size==(1536,512)
    lookup={r['target_id']:r for r in objects};split_ids={}
    for split in ['train','val']:
        rows=read(DEST/f'{split}.json');split_ids[split]={r['target_id'] for r in rows}
        for r in rows:
            obj=lookup[r['target_id']];assert r['split']==obj['split']
            assert r['messages'][:-1]==read(ROOT/'prompts/inference.json')['direct']
            assert json.loads(r['messages'][-1]['content'])=={'class':'QSO','redshift':round(obj['redshift'],3)}
        assert read(COMBINED/f'{split}.json')==read(ROOT/f'data/train/core/{split}.json')+rows
    assert not split_ids['train']&split_ids['val'] and split_ids['train']|split_ids['val']==ids
    for directory in [DEST,COMBINED]:
        manifest=read(directory/'report.json')
        for name,digest in manifest['file_sha256'].items():assert sha(directory/name)==digest
        assert sha(directory/'image_manifest.json')==manifest['image_manifest_sha256']
    result={'passed':True,'train':report['train'],'validation':report['validation'],
            'existing_train_val_test_overlap':0,'minimum_separation_to_excluded_arcsec':float(dist.arcsec.min()),
            'new_train_validation_overlap':0,'existing_files_unchanged':True,'label_sources_verified':True,
            'arrays_and_images_verified':True,'student_inputs_have_no_target_labels':True,'teacher_calls':0,
            'report_sha256':sha(OUT/'report.json')}
    write(OUT/'verification.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','export','verify','all']);a=p.parse_args()
    if a.stage in ['prepare','all']:prepare()
    if a.stage in ['export','all']:export()
    if a.stage in ['verify','all']:verify()
