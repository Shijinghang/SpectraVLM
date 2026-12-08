#!/usr/bin/env python3
"""Prepare a held-out high-redshift DESI supplement; never change the base test."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import requests
from astropy.coordinates import SkyCoord
from astropy.io import ascii, fits

from project_utils import ROOT, read, write, sha
from spectral_llm.data.rendering import _safe_pickle_loads, prepare_spectrum, render
import build_catalog_qa as catalog

OUT = ROOT / 'data/generation/highz_test_v1'
RAW = ROOT / 'data/catalogs/raw/desi_highz_yang2023'
CAT = ROOT / 'data/catalogs/highz_test_v1'
STORE = str(ROOT / os.environ.get('SPECTRAVLM_DESI_SUPERSET', 'data/raw/desi_superset.lmdb'))
SEED = 20261016


def priority(tid):
    return hashlib.sha256(f'{SEED}:{tid}'.encode()).hexdigest()


def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, np.generic): return plain(x.item())
    if isinstance(x, float) and not math.isfinite(x): return None
    if isinstance(x, bytes): return x.decode().strip()
    return x


def exclusion_positions(target_ids, cache_dir=OUT):
    """Resolve every excluded object, including extension objects absent from master."""
    target_ids = {int(t) for t in target_ids}
    master = ds.dataset(ROOT/'data/catalogs/master.parquet', format='parquet')
    positions = master.to_table(columns=['targetid','ra','dec'],
        filter=ds.field('targetid').isin(sorted(target_ids))).to_pandas()
    missing = target_ids - set(positions.targetid)
    cache_path = cache_dir/'exclusion_extra_positions.json'
    cache = {int(r['targetid']): r for r in read(cache_path)} if cache_path.exists() else {}
    unresolved = missing - set(cache)
    if unresolved:
        env = lmdb.open(STORE, readonly=True, lock=False, readahead=False)
        try:
            with env.begin() as tx:
                for tid in sorted(unresolved):
                    raw = tx.get(str(tid).encode())
                    assert raw is not None, f'Cannot resolve exclusion position: {tid}'
                    native = _safe_pickle_loads(raw)['catalog']
                    cache[tid] = {'targetid':tid, 'ra':float(native['TARGET_RA']),
                                  'dec':float(native['TARGET_DEC']), 'source':'native_superset_catalog'}
        finally:
            env.close()
        write(cache_path, list(cache.values()))
    if missing:
        positions = pd.concat([positions, pd.DataFrame([cache[t] for t in sorted(missing)])], ignore_index=True)
    assert set(positions.targetid) == target_ids
    assert np.isfinite(positions[['ra','dec']].to_numpy()).all()
    return positions


def prepare(min_redshift=5, generation_root=OUT, tap_directory=RAW/'tap'):
    OUT = generation_root
    OUT.mkdir(parents=True, exist_ok=True); CAT.mkdir(parents=True, exist_ok=True)
    paper = ascii.read(RAW / 'table1.dat', format='cds', readme=str(RAW / 'ReadMe'))
    paper = [{'paper_row': i, 'name': str(r['DESI']), 'ra': float(r['RAdeg']),
              'dec': float(r['DEdeg']), 'redshift': float(r['z'])}
             for i, r in enumerate(paper) if r['z'] >= min_redshift]
    schema = {r['column_name'] for r in read(ROOT / 'data/catalogs/raw/desi_dr1/photometry_schema.json')['columns']}
    wanted = ['targetid', 'ra', 'dec', 'ls_id', 'release', 'morphtype', 'ebv', 'ref_epoch']
    wanted += [prefix + b for b in ['g','r','z','w1','w2'] for prefix in
               ['flux_', 'flux_ivar_', 'mw_transmission_', 'nobs_', 'fracmasked_', 'fracflux_', 'allmask_', 'wisemask_']]
    columns = [c for c in wanted if c in schema]
    def fetch(offset):
        path = tap_directory / f'photometry_{offset:04d}.csv'
        batch = paper[offset:offset + 25]
        boxes = []
        for r in batch:
            dy = 1 / 3600; dx = dy / math.cos(math.radians(r['dec']))
            assert 0 < r['ra'] - dx < r['ra'] + dx < 360
            boxes.append(f"(ra BETWEEN {r['ra']-dx} AND {r['ra']+dx} AND dec BETWEEN {r['dec']-dy} AND {r['dec']+dy})")
        sql = f"SELECT {','.join(columns)} FROM desi_dr1.photometry WHERE " + ' OR '.join(boxes)
        if path.exists():
            assert read(path.with_suffix('.json'))['query'] == sql
        else:
            response = requests.post('https://datalab.noirlab.edu/tap/sync', data={
                'REQUEST':'doQuery', 'LANG':'ADQL', 'FORMAT':'csv', 'QUERY':sql, 'MAXREC':'1000'}, timeout=(20,120))
            response.raise_for_status()
            assert response.text.startswith('targetid,'), response.text[:500]
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(response.text)
            write(path.with_suffix('.json'), {'query':sql, 'endpoint':'https://datalab.noirlab.edu/tap/sync', 'sha256':sha(path)})
        frame = pd.read_csv(path)
        results=[]
        for obj in batch:
            candidates=[]
            for local in frame.to_dict('records'):
                distance=catalog.separation(obj['ra'],obj['dec'],local['ra'],local['dec'])
                if distance <= 1: candidates.append((distance,local))
            candidates.sort(key=lambda x:x[0])
            # Multiple TARGETIDs can encode the same source: retain alternatives for native selection.
            results.append({**obj,'matches':[{'separation_arcsec':d,'local':plain(r)} for d,r in candidates]})
        print(f'Paper matches {offset}: {sum(bool(r["matches"]) for r in results)}/{len(batch)}',flush=True)
        return results
    matches=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(fetch,range(0,len(paper),25)): matches.extend(result)
    write(OUT/'paper_matches.json',matches)


def select(generation_root=OUT, catalog_root=CAT, extra_excluded_ids=(),
           extra_excluded_positions=(), target_counts=None, training=False):
    OUT, CAT = generation_root, catalog_root
    if (CAT/'objects.json').exists():
        print('Frozen high-z objects already selected; reusing',flush=True);return
    OUT.mkdir(parents=True,exist_ok=True);CAT.mkdir(parents=True,exist_ok=True)
    policy=read(ROOT/'configs/label_selection_final.json')
    used=set()
    for group in ['core','extensions']:
        for split in ['train','val']:
            used.update(str(r['target_id']) for r in read(ROOT/f'data/train/{group}/{split}.json'))
    existing=read(ROOT/'data/test/desi/test_labels.json');used.update(str(r['target_id']) for r in existing)
    used.update(str(t) for t in extra_excluded_ids)
    numeric=[int(t) for t in used if t.isdigit()]
    master=ds.dataset(ROOT/'data/catalogs/master.parquet',format='parquet')
    positions=exclusion_positions(numeric, cache_dir=OUT)
    if extra_excluded_positions:
        positions=pd.concat([positions,pd.DataFrame(extra_excluded_positions)],ignore_index=True)
    coords=SkyCoord(positions.ra.to_numpy(),positions.dec.to_numpy(),unit='deg')
    bad=set(pd.read_csv(ROOT/'data/catalogs/raw/desi_dr1_calibration/affected_targets.csv').targetid)
    low=master.to_table(filter=(ds.field('qso_vac_z')>4)&(ds.field('qso_vac_z')<5)&(ds.field('dr1_survey')=='main')).to_pylist()
    candidates={int(r['targetid']):r for r in low}
    with fits.open(ROOT/'data/catalogs/raw/desi_dr1_qso/QSO_cat_iron_cumulative_v0.fits',memmap=True) as h:
        d=h[1].data;ix=np.flatnonzero(np.isin(d['TARGETID'],list(candidates)))
        cols=['TARGETID','Z','ZWARN','COADD_FIBERSTATUS','QSO_MASKBITS','COADD_EXPTIME','TILEID','LASTNIGHT','SURVEY','PROGRAM']
        f=pd.DataFrame({k.lower():np.array(d[k][ix], dtype=str if k in ['SURVEY','PROGRAM']
                        else float if k in ['Z','COADD_EXPTIME'] else np.int64) for k in cols});f['source_row']=ix
    f=f[(f.qso_maskbits>0)&f.survey.eq('main')&f.coadd_fiberstatus.eq(0)&np.isfinite(f.z)&f.z.gt(0)]
    reliable=f[f.zwarn.eq(0)].groupby('targetid').z.agg(['min','max'])
    conflict=set(reliable.index[(reliable['max']-reliable['min'])/(1+reliable['min'])>.01])
    chosen=f.sort_values(['targetid','coadd_exptime','lastnight','tileid'],ascending=[True,False,False,True]).drop_duplicates('targetid')
    with fits.open(ROOT/'data/catalogs/raw/desi_dr1_zlya/qso_cat_dr1_main_dark_healpix_zlya-v0.fits',memmap=True) as h:
        d=h[1].data;m=np.isin(d['TARGETID'],list(candidates));zlya={int(t):(float(z),int(w)) for t,z,w in zip(d['TARGETID'][m],d['Z'][m],d['ZWARN'][m])}
    regular=[]
    for q in chosen.itertuples():
        l=candidates[q.targetid];z=float(q.z);source='DESI_DR1_QSO_AFTERBURNER'
        if q.targetid in conflict or not l['dr1_zcat_primary']:continue
        if l['dr1_coadd_fiberstatus']!=0:continue
        zz,zw=zlya.get(q.targetid,(None,None))
        if q.program=='dark' and zz is not None and zw==0 and np.isfinite(zz) and zz>1.6 and abs(zz-z)/(1+z)<=.01:
            z=zz;source+='_ZLYA'
        if not 4<z<5:continue
        if l['vi_quality'] is not None and l['vi_quality']>=3 and not l['vi_conflict']:
            if l['vi_class']!='QSO' or abs(l['vi_z']-z)/(1+abs(l['vi_z']))>.01:continue
        regular.append({'target_id':int(q.targetid),'ra':l['ra'],'dec':l['dec'],'redshift':z,
                        'reference_source':source,'reference_source_row':int(q.source_row),'local':l,
                        'selection_stratum':'4_to_4.5' if z<4.5 else '4.5_to_5'})
    paper=[]
    for p in read(OUT/'paper_matches.json'):
        for match in p['matches']:
            l=match['local'];tid=int(l['targetid'])
            for b in ['g','r','z','w1','w2']:
                flux,iv=l.get('flux_'+b),l.get('flux_ivar_'+b)
                l['phot_valid_'+b]=bool(flux is not None and iv is not None and flux>0 and iv>0 and flux*math.sqrt(iv)>=3)
            paper.append({'target_id':tid,'ra':float(l['ra']),'dec':float(l['dec']),'redshift':p['redshift'],
                          'reference_source':'DESI_HIGHZ_YANG2023_VI','reference_source_row':p['paper_row'],
                          'paper_name':p['name'],'paper_separation_arcsec':match['separation_arcsec'],'local':l,
                          'selection_stratum':'4_to_4.5' if p['redshift']<4.5 else '4.5_to_5' if p['redshift']<5 else '5_to_5.5' if p['redshift']<5.5 else '5.5_to_6' if p['redshift']<6 else '6_plus'})
    targets=target_counts or {'4_to_4.5':100,'4.5_to_5':100,'5_to_5.5':10,'5.5_to_6':10,'6_plus':10}
    objects=[];locals_=[];audit=[];counts={k:0 for k in targets}
    env=lmdb.open(STORE,readonly=True,lock=False,readahead=False)
    for c in sorted(regular+paper,key=lambda x:(x['selection_stratum'],priority(x['target_id']),
                    0 if x['reference_source']=='DESI_HIGHZ_YANG2023_VI' else 1)):
        tid=c['target_id'];stratum=c['selection_stratum'];reasons=[]
        # Keep a reserve for each >=5 bin if a different bin has too few local spectra.
        cap=targets[stratum] if training or c['redshift']<5 else 30
        if counts[stratum]>=cap:continue
        if str(tid) in used:reasons.append('used_target_id')
        _,sep,_=SkyCoord([c['ra']],[c['dec']],unit='deg').match_to_catalog_sky(coords)
        if sep.arcsec[0]<1:reasons.append('within_1arcsec_of_training_validation_or_base_test')
        if any(catalog.separation(c['ra'],c['dec'],r['ra'],r['dec'])<1 for r in objects):reasons.append('duplicate_supplement_position')
        if tid in bad:reasons.append('known_calibration_problem')
        with env.begin() as tx:raw=tx.get(str(tid).encode())
        if raw is None:reasons.append('native_spectrum_unavailable')
        if reasons:audit.append({'target_id':tid,'stratum':stratum,'reasons':reasons});continue
        sample=_safe_pickle_loads(raw);native=sample['catalog'];spectrum=sample['spectrum']
        for field,expected in [('SURVEY','main'),('OBJTYPE','TGT'),('COADD_FIBERSTATUS',0),('ZCAT_PRIMARY',True)]:
            if native.get(field)!=expected:reasons.append('native_'+field.lower())
        f0=np.asarray(spectrum['flux']);iv=np.asarray(spectrum['ivar'])
        if not (f0.shape==iv.shape==(7781,) and np.isfinite(f0).all() and np.isfinite(iv).all() and (iv>=0).all() and (iv>0).sum()>100):reasons.append('invalid_arrays')
        l=c['local']
        if not any(l.get('phot_valid_'+b,False) for b in ['g','r','z','w1','w2']):reasons.append('no_usable_legacy_photometry')
        if c['reference_source']!='DESI_HIGHZ_YANG2023_VI' and any(native[k]!=l['dr1_'+k.lower()] for k in ['SURVEY','PROGRAM','HEALPIX']):reasons.append('native_coadd_mismatch')
        if catalog.separation(c['ra'],c['dec'],native['TARGET_RA'],native['TARGET_DEC'])>1:reasons.append('native_position_mismatch')
        if reasons:audit.append({'target_id':tid,'stratum':stratum,'reasons':reasons});continue
        # Materialize native spectra locally so the final test is self-contained.
        spectral_path=ROOT/'data/raw'/OUT.name/'spectra'/f'{tid}.npz';spectral_path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(spectral_path,flux=f0,ivar=iv)
        image_tmp=OUT/f'{tid}.png';plot=render(prepare_spectrum(f0,iv),image_tmp)
        image_hash=sha(image_tmp);image_path=ROOT/f'data/images/{image_hash[:2]}/{image_hash}.png';image_path.parent.mkdir(parents=True,exist_ok=True)
        if image_path.exists():image_tmp.unlink()
        else:image_tmp.replace(image_path)
        obj={k:v for k,v in c.items() if k!='local'}
        obj.update(class_='QSO',split='train' if training else 'test',modality='spectrum' if training else 'both',reference_redshift_full_precision=c['redshift'],
                   image=str(image_path.relative_to(ROOT)),native_spectrum_sha256=hashlib.sha256(raw).hexdigest(),
                   spectrum_file=str(spectral_path.relative_to(ROOT)),native_metadata=plain(native),plot=plot)
        obj['class']=obj.pop('class_');objects.append(plain(obj));locals_.append(plain(l));counts[stratum]+=1
        audit.append({'target_id':tid,'stratum':stratum,'reasons':[]})
        if len(objects)%20==0:print('Selected',len(objects),counts,flush=True)
    env.close()
    write(OUT/'selection_audit.json',audit)
    write(CAT/'objects.json',objects)
    pq.write_table(pa.Table.from_pylist(locals_),CAT/'legacy_subset.parquet')
    write(OUT/'selection_report.json',{'counts':counts,'objects':len(objects),'minimum_z5_met':sum(r['redshift']>=5 for r in objects)>=20,
          'frozen_main_policy_sha256':sha(ROOT/'configs/label_selection_final.json'),
          'highz_reference_exception':'Separate supplement uses published DESI high-z visual-fit references; MAIN primary good-fiber spectra and spatial split exclusion retained.',
          'paper_uncertainty':'Typical 0.03; BAL/weak-line cases may be 0.05-0.1; not precision systemic redshifts.'})
    print('Selection completed',counts,flush=True)


def config():
    c=read(ROOT/'configs/catalog_qa.json');c.update(catalog_root=str(CAT.relative_to(ROOT)),generation_root=str(OUT.relative_to(ROOT)),batch_size=1000)
    return c


def export():
    objects=read(CAT/'objects.json');observations={r['target_id']:r for r in read(CAT/'observations.json')}
    eligible=[r for r in objects if observations[r['target_id']]['usable']]
    # Use a fixed redshift allocation, never model predictions or visual appeal.
    selected=[]
    for stratum,limit in [('4_to_4.5',100),('4.5_to_5',100),('5_to_5.5',10),('5.5_to_6',10),('6_plus',10)]:
        pool=sorted([r for r in eligible if r['selection_stratum']==stratum],key=lambda r:priority(r['target_id']))
        selected.extend(pool[:limit])
    selected_ids={r['target_id'] for r in selected}
    needed=max(0,30-sum(r['redshift']>=5 for r in selected))
    reserve=sorted([r for r in eligible if r['redshift']>=5 and r['target_id'] not in selected_ids],key=lambda r:priority(r['target_id']))
    selected.extend(reserve[:needed]);selected.sort(key=lambda r:(r['redshift'],r['target_id']))
    assert sum(r['redshift']>=5 for r in selected)>=20,'Insufficient usable z>=5 objects; do not publish an incomplete supplement'
    assert len(selected)==len({r['target_id'] for r in selected})
    spectrum_prompt=read(ROOT/'prompts/inference.json')['direct']
    labels=[{'target_id':r['target_id'],'class':'QSO','redshift':r['redshift'],
             'reference_source':r['reference_source'],'reference_source_row':r['reference_source_row'],
             'redshift_reference_uncertainty_note': 'Typical 0.03; 0.05-0.1 for strong BAL or weak-line quasars'
                if r['redshift']>=5 else 'DESI DR1 final catalog redshift; frozen baseline policy',
             'selection_stratum':r['selection_stratum']} for r in selected]
    source_names={'spectrum':'catalog_spectrum','joint':'catalog_joint','catalog_only':'catalog_only'}
    outputs={}
    for mode,base_name in source_names.items():
        rows=[]
        for r in selected:
            messages=spectrum_prompt if mode=='spectrum' else catalog.messages_for(observations[r['target_id']],mode,False)
            rows.append({'sample_id':f"{r['target_id']}:highz_test_v1:{mode}",'target_id':r['target_id'],
                         'task_type':'joint','image':None if mode=='catalog_only' else r['image'],'messages':messages})
        dest=ROOT/f'data/test/highz_{mode}'
        catalog.save_dataset(dest,{'test_joint.json':rows,'test_labels.json':labels},rows,
                             input_modality='spectrum_only' if mode=='spectrum' else mode,
                             objects=len(rows),complete=True,selection='High-redshift supplement; not an unbiased population sample')
        base=ROOT/'data/test'/base_name
        baseline=read(base/'test_joint.json');baseline_labels=read(base/'test_labels.json')
        assert not {r['target_id'] for r in baseline}&{r['target_id'] for r in rows}
        combined=ROOT/f'data/test/final_{mode}'
        catalog.save_dataset(combined,{'test_joint.json':baseline+rows,'test_labels.json':baseline_labels+labels},baseline+rows,
                             input_modality='spectrum_only' if mode=='spectrum' else mode,complete=True,
                             objects=len(baseline)+len(rows),base_objects=len(baseline),highz_objects=len(rows),
                             metric_policy='Report base and high-z strata separately as well as the combined result')
        outputs[mode]={'supplement':str(dest.relative_to(ROOT)),'combined':str(combined.relative_to(ROOT))}
    from collections import Counter
    report={'complete':True,'selected':len(selected),'z_ge_5':sum(r['redshift']>=5 for r in selected),
            'redshift_min':min(r['redshift'] for r in selected),'redshift_max':max(r['redshift'] for r in selected),
            'strata':dict(Counter(r['selection_stratum'] for r in selected)),
            'reference_sources':dict(Counter(r['reference_source'] for r in selected)),
            'prepared_candidates':len(objects),'photometry_eligible':len(eligible),
            'outputs':outputs,'base_objects':14581,'combined_objects':14581+len(selected),
            'minimum_z_ge_5_requirement_met':True,'selection_seed':SEED,
            'source_policy':'4<z<5 uses frozen DR1 criteria; z>=5 uses Yang et al. 2023 Table 1 visual-fit references, MAIN primary good-fiber spectra. Separate redshift-tail supplement.',
            'no_model_predictions_used':True,'models_called':0,
            'catalog_file_sha256':sha(RAW/'table1.dat'),'script_sha256':sha(Path(__file__))}
    write(OUT/'selected_objects.json',selected);write(OUT/'report.json',report)
    # A small, deterministic viewing sheet; answer labels are outside the input images.
    samples=[]
    for stratum in ['4_to_4.5','4.5_to_5','5_to_5.5','5.5_to_6','6_plus']:
        rows=[r for r in selected if r['selection_stratum']==stratum]
        if rows:samples.append(rows[len(rows)//2])
    text=['# 高红移测试补充样例','',f'共 {len(selected)} 个对象，其中 z≥5 为 {report["z_ge_5"]} 个。三种输入使用相同对象和参考标签。','',
          'z≥5 的参考来自 Yang et al. 2023 的 DESI 高红移人工拟合目录；典型红移不确定性约 0.03，强 BAL 或弱线对象可能为 0.05–0.1。此处图像没有标签或谱线位置标注。','']
    import os
    dest=ROOT/'data/test/highz_spectrum/showcase.md'
    for r in samples:
        text += [f"## TARGETID {r['target_id']}，参考 z={r['redshift']:.3f}",'',
                 f"来源：{r['reference_source']}；原始光谱：`{r['spectrum_file']}`。",'',
                 f"![光谱]({os.path.relpath(ROOT/r['image'],dest.parent)})",'']
    dest.write_text('\n'.join(text))
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','select','fetch','normalize','export']);a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='select':select()
    elif a.stage=='fetch':catalog.fetch(config())
    elif a.stage=='normalize':catalog.normalize(config())
    else:export()


if __name__=='__main__':main()
