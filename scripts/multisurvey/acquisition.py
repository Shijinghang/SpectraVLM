"""Catalog-only selection and verified, resumable native-spectrum acquisition."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import gzip
import io
import json
from pathlib import Path
import time
import threading
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
from project_utils import ROOT, read, write, sha
from .common import CFG, GEN, RAW, CLASSES, clean, status, frozen_write, jsonl, append, stable

IMAGE_LOCK = threading.Lock()
IMAGE_POOL = None


def render_download(fits_path,survey,sid):
    from spectral_llm.data.native_rendering import read_fits
    from .imaging import store_image
    arr=read_fits(ROOT/fits_path,survey)
    assert arr['valid'].sum()>=500
    return store_image(arr,survey+'_'+sid,survey)


def xyz(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.column_stack((np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)))


def isolated(frame, excluded, radius=5):
    if not len(frame) or not len(excluded): return frame
    tree = cKDTree(xyz(excluded[:, 0], excluded[:, 1]))
    dist, _ = tree.query(xyz(frame.ra.to_numpy(), frame.dec.to_numpy()), workers=4)
    return frame[dist > 2*np.sin(np.radians(radius/3600)/2)].copy()


def existing_positions():
    out = GEN/'selection/existing_positions.json'
    if out.exists(): return read(out)
    import pyarrow as pa
    import pyarrow.dataset as ds
    ids = {}; extras = []
    for split, p in [('train', ROOT/CFG['source_train']/'train.json'),
                     ('val', ROOT/CFG['source_train']/'val.json'),
                     ('test', ROOT/'data/test/display_v2/final_spectrum/test_joint.json'),
                     ('test', ROOT/'data/test/display_v2/extensions/extension_test_inputs.json')]:
        for row in read(p):
            tid = str(row['target_id'])
            assert tid not in ids or ids[tid] == split, f'Existing split collision: {tid}'
            ids[tid] = split
    tab = ds.dataset(ROOT/'data/catalogs/master.parquet').to_table(columns=['targetid', 'ra', 'dec'],
                  filter=ds.field('targetid').isin(pa.array([int(t) for t in ids])))
    result = {str(r['targetid']): {'target_id': str(r['targetid']), 'ra': r['ra'], 'dec': r['dec'],
                                 'split': ids[str(r['targetid'])]} for r in tab.to_pylist()}
    # Published high-z objects and extension sources may live outside the master.
    for p in [ROOT/'data/catalogs/multisurvey_v1/objects.json',
              ROOT/'data/catalogs/highz_multimodal_v1/objects.json']:
        if p.exists():
            for row in read(p):
                tid = str(row['target_id'])
                if tid in ids and row.get('ra') is not None:
                    result[tid] = {'target_id': tid, 'ra': row['ra'], 'dec': row['dec'], 'split': ids[tid]}
    # The high-z manifests contain authoritative source coordinates.
    for p in sorted((ROOT/'data/generation').glob('highz_*/*.json')):
        try: obj = read(p)
        except (ValueError, OSError): continue
        if not isinstance(obj, list): continue
        for row in obj:
            if not isinstance(row, dict): continue
            tid = str(row.get('target_id', row.get('targetid', '')))
            ra, dec = row.get('ra'), row.get('dec')
            if tid in ids and ra is not None and dec is not None:
                result[tid] = {'target_id': tid, 'ra': ra, 'dec': dec, 'split': ids[tid]}
    missing = sorted(set(ids)-set(result))
    write(GEN/'selection/missing_existing_positions.json', missing)
    assert not missing, f'{len(missing)} existing objects need positions: {missing[:5]}'
    for row in read(ROOT/'data/provenance/source_records/data/experiments/cross_survey_pilot_v1/sources.json'):
        extras.append({'target_id': row['survey_name']+':'+row['source_id'], 'ra': row['ra'],
                       'dec': row['dec'], 'split': 'test'})
    rows = list(result.values())+extras
    assert np.isfinite([[r['ra'], r['dec']] for r in rows]).all()
    write(out, rows); return rows


def select_lamost():
    output = GEN/'selection/lamost.json'
    if output.exists(): return read(output)
    ensure_lamost_catalog()
    base = existing_positions(); excluded = np.array([[r['ra'], r['dec']] for r in base])
    rng = np.random.default_rng(CFG['seed']); frames = []; counts = Counter()
    cols = ['obsid','uid','gaia_source_id','ra','dec','z','z_err','class','fibermask','snrg','snrr']
    for n, chunk in enumerate(pd.read_csv(CFG['lamost_catalog'], usecols=cols, chunksize=400000,
                                        dtype={'uid':str, 'gaia_source_id':str}), 1):
        counts['scanned'] += len(chunk)
        chunk['class'] = chunk['class'].str.strip().str.upper()
        good = chunk['class'].isin(CLASSES) & (chunk.fibermask == 0)
        good &= np.isfinite(chunk.ra) & np.isfinite(chunk.dec)
        good &= np.isfinite(chunk.snrg) & np.isfinite(chunk.snrr) & (chunk.snrg > 0) & (chunk.snrr > 0)
        good &= (chunk['class'] == 'STAR') | (np.isfinite(chunk.z) & (chunk.z > 0))
        part = chunk[good].copy(); counts['eligible_observations'] += len(part); frames.append(part)
        status('selecting_lamost', **counts)
    allrows = pd.concat(frames, ignore_index=True); del frames
    # Repeated reliable observations must agree, before choosing one observation.
    stats = allrows.groupby('uid', sort=False).agg(classes=('class','nunique'), zmin=('z','min'), zmax=('z','max'))
    conflicts = stats[(stats.classes > 1) | ((stats.zmin > 0) & ((stats.zmax-stats.zmin)/(1+stats.zmin) > .01))]
    allrows = allrows[~allrows.uid.isin(conflicts.index)].copy()
    allrows['quality_snr'] = np.maximum(allrows.snrg, allrows.snrr)
    allrows.sort_values(['quality_snr','obsid'], ascending=[False,True], inplace=True)
    pool = allrows.drop_duplicates('uid').copy(); counts['repeat_conflict_objects'] = len(conflicts)
    pool = isolated(pool, excluded, CFG['exclusion_arcsec'])
    # Gaia identity adds a check independent of angular separation.
    gaia_excluded = set()
    for p in [ROOT/'data/catalogs/multisurvey_v1/observations.json']:
        for row in read(p):
            match = row.get('matches', {}).get('gaia', {})
            if match.get('status') == 'matched': gaia_excluded.add(str(match['source_id']))
    pool = pool[~pool.gaia_source_id.isin(gaia_excluded)].copy()
    pool['draw'] = rng.random(len(pool)); selected = []
    for cls in CLASSES:
        group = pool[pool['class'] == cls].sort_values('draw')
        # Remove close coordinates even when the release has different uid values.
        wanted = sum(CFG['lamost_per_class'].values()); positions = []
        for row in group.to_dict('records'):
            point = xyz([row['ra']], [row['dec']])[0]
            if positions and np.min(np.linalg.norm(np.array(positions)-point, axis=1)) <= 2*np.sin(np.radians(1/3600)/2): continue
            positions.append(point); selected.append(row)
            if len(positions) >= wanted: break
        assert len(positions) >= wanted, f'Insufficient LAMOST {cls}: {len(positions)}'
    records = []; idset = set()
    for cls in CLASSES:
        group = [r for r in selected if r['class'] == cls]; start = 0
        for split, count in CFG['lamost_per_class'].items():
            part = group[start:start+count]; start += count
            spectrum_styles = ['explanation']*round(count*CFG['explanation_fraction'])+['direct']*(count-round(count*CFG['explanation_fraction']))
            rng.shuffle(spectrum_styles)
            for i, (r, style) in enumerate(zip(part, spectrum_styles)):
                sid = str(int(r['obsid'])); assert sid not in idset; idset.add(sid)
                mod = None
                if split in ('train','val'):
                    n = CFG['catalog_per_class_modality'][split]
                    mod = 'joint' if i < n else 'catalog_only' if i < 2*n else None
                elif split == 'test': mod = 'both'
                records.append(clean({**r, 'survey':'LAMOST', 'source_id':sid, 'target_id':'LAMOST:'+sid,
                    'group_id':'LAMOST:'+str(r['uid']), 'split':split,
                    'reference_source':'LAMOST_DR11_V2_GENERAL',
                    'redshift':None if cls == 'STAR' else float(r['z']),
                    'answer_style':style if split == 'train' else 'direct', 'catalog_modality':mod}))
    # Independent stratified allocation of catalog answer styles.
    for cls in CLASSES:
        for mode in ('joint','catalog_only'):
            part = [r for r in records if r['split']=='train' and r['class']==cls and r['catalog_modality']==mode]
            styles = ['explanation']*round(len(part)*.3)+['direct']*(len(part)-round(len(part)*.3)); rng.shuffle(styles)
            for row, style in zip(part, styles): row['catalog_answer_style'] = style
    frozen_write(output, records)
    write(GEN/'selection/lamost_report.json', {**counts, 'selected':dict(Counter(r['split']+':'+r['class'] for r in records)),
          'catalog_sha256':sha(CFG['lamost_catalog']), 'seed':CFG['seed'],
          'policy':'DR11 v2; fibermask=0; g/r SNR both positive; class and extragalactic z valid; repeat conflicts excluded; no model outputs'})
    return records


def ensure_lamost_catalog():
    path=ROOT/CFG['lamost_catalog']
    if path.exists():return
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.part')
    url='https://www.lamost.org/dr11/v2.0/catdl?name=dr11_v2.0_LRS_catalogue.csv.gz'
    offset=tmp.stat().st_size if tmp.exists() else 0
    response=requests.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(20,180))
    response.raise_for_status()
    if response.status_code!=206:offset=0
    total=int(response.headers.get('Content-Length',0))+offset;written=offset;last=time.time()
    with tmp.open('ab' if offset else 'wb') as f:
        for chunk in response.iter_content(4*1024*1024):
            f.write(chunk);written+=len(chunk)
            if time.time()-last>=10:
                status('downloading_lamost_v2_catalog',bytes=written,total_bytes=total or None);last=time.time()
    # Reading the entire gzip verifies its CRC and complete stream before commit.
    with gzip.open(tmp,'rb') as f:
        header=f.readline().decode();assert 'obsid' in header and 'fibermask' in header
        while f.read(8*1024*1024):pass
    tmp.replace(path);write(GEN/'selection/lamost_catalog_source.json',{'release':'LAMOST_DR11_V2.0','url':url,
          'path':str(path.relative_to(ROOT)),'sha256':sha(path),'bytes':path.stat().st_size,
          'older_local_candidate_catalog_used':False})


def select_sdss():
    output = GEN/'selection/sdss.json'
    if output.exists(): return read(output)
    base = existing_positions()+select_lamost()
    excluded = np.array([[r['ra'],r['dec']] for r in base]); rng = np.random.default_rng(CFG['seed']+1)
    pools = {c:pd.DataFrame() for c in ('STAR','GALAXY')}
    pool_size = CFG.get('sdss_candidate_pool_per_class', 7000)
    for chunk in pd.read_csv(CFG['sdss_catalog'], chunksize=250000, dtype={'specObjID':str}):
        good = chunk['class'].isin(pools) & (chunk.zWarning==0) & (chunk.snMedian>0)
        good &= (chunk['class']=='STAR') | (np.isfinite(chunk.z)&(chunk.z>0))
        part = isolated(chunk[good].copy(), excluded); part['draw'] = rng.random(len(part))
        for cls in pools:
            pools[cls] = pd.concat([pools[cls],part[part['class']==cls]]).nsmallest(pool_size,'draw')
    candidates = []
    for cls, pool in pools.items():
        for row in pool.to_dict('records'):
            row.update(plate=int(row['specObjID'])>>50, source_id=row['specObjID'],
                       fiberID=int(row['fiberID']), mjd=int(row['mjd']))
            candidates.append(row)
    # The primary DR16Q redshift is authoritative; never substitute Z_PIPE.
    from astropy.io import fits
    with fits.open(CFG['dr16q_catalog'], memmap=True) as h:
        d = h[1].data
        selected_qso=(d['IS_QSO_FINAL']>0)&np.isfinite(d['RA'])&np.isfinite(d['DEC'])
        qso_positions=np.column_stack((np.asarray(d['RA'][selected_qso],float),np.asarray(d['DEC'][selected_qso],float)))
        good = (d['IS_QSO_FINAL']==1)&(d['ZWARNING']==0)&np.isfinite(d['Z'])&(d['Z']>0)&(d['SN_MEDIAN_ALL']>0)
        ix = rng.permutation(np.flatnonzero(good)); q = []
        for j in ix[:max(20000,pool_size*3)]:
            r = d[j]; plate,mjd,fiber = int(r['PLATE']),int(r['MJD']),int(r['FIBERID'])
            q.append({'ra':float(r['RA']),'dec':float(r['DEC']),'class':'QSO','z':float(r['Z']),
                      'z_pipe':float(r['Z_PIPE']),'plate':plate,'mjd':mjd,'fiberID':fiber,
                      'instrument':'BOSS' if plate>=3500 else 'SDSS',
                      'source_id':f'{plate:04d}-{mjd:05d}-{fiber:04d}',
                      'source_z':str(r['SOURCE_Z']).strip(),'label_source':'SDSS_DR16Q'})
        q = isolated(pd.DataFrame(q),excluded).head(pool_size); candidates += q.to_dict('records')
    # A final DR16Q quasar must not simultaneously serve as a STAR/GALAXY
    # reference just because an automated spectrum fit used another template.
    non_qso=pd.DataFrame([r for r in candidates if r['class']!='QSO'])
    non_qso=isolated(non_qso,qso_positions,radius=1.)
    candidates=non_qso.to_dict('records')+[r for r in candidates if r['class']=='QSO']
    # Fetch primary/NOQSO metadata before selecting the frozen test candidates.
    verified = []
    for cls in CLASSES:
        group = [r for r in candidates if r['class']==cls]
        selected = []; positions = []
        for offset in range(0,len(group),50):
            block = group[offset:offset+50]
            if cls == 'QSO': metadata = {}
            else:
                ids = ','.join(r['specObjID'] for r in block)
                cache = GEN/f'selection/sdss_metadata/{cls}_{offset:05d}_{stable(ids)[:10]}.json'
                if cache.exists(): metadata = read(cache)
                else:
                    query = ('select specObjID,sciencePrimary,class,z,zWarning,z_noqso,class_noqso,zwarning_noqso '
                             f'from SpecObjAll where specObjID in ({ids})')
                    metadata=None
                    for attempt in range(2):
                        try:
                            response=requests.get('https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch',
                                params={'cmd':query,'format':'csv'},timeout=120);response.raise_for_status()
                            text=response.text; text=text[text.index('specObjID,'):]
                            frame=pd.read_csv(io.StringIO(text),dtype={'specObjID':str})
                            metadata={r['specObjID']:clean(r) for r in frame.to_dict('records')}
                            write(cache,metadata);break
                        except Exception as exc:
                            if attempt:
                                write(cache.with_suffix('.failure.json'),{'status':'metadata_unavailable',
                                      'specobj_ids':[r['specObjID'] for r in block],'error':str(exc)[:500]})
                    if metadata is None:continue
            for row in block:
                r = clean(row)
                if cls != 'QSO':
                    meta = metadata.get(r['specObjID'])
                    if not meta or meta['sciencePrimary'] != 1 or meta['zWarning'] != 0 or meta['class'] != cls: continue
                    if cls=='GALAXY' and r['instrument']=='BOSS':
                        if meta['class_noqso']!='GALAXY' or meta['zwarning_noqso']!=0 or not meta['z_noqso'] or meta['z_noqso']<=0: continue
                        if abs(meta['z']-meta['z_noqso'])/(1+meta['z_noqso'])>.01: continue
                        r['z'] = meta['z_noqso']; r['redshift_column']='Z_NOQSO'
                    else:r['z']=meta['z'];r['redshift_column']='Z'
                    r['spectral_metadata']=meta
                point=xyz([r['ra']],[r['dec']])[0]
                if positions and np.min(np.linalg.norm(np.array(positions)-point,axis=1))<=2*np.sin(np.radians(1/3600)/2):continue
                positions.append(point)
                if CFG.get('sdss_legacy_route_by_survey'):r['sdss_catalog_survey']=r.get('survey')
                r.update(survey='SDSS',split='test',target_id='SDSS:'+r['source_id'],group_id='SDSS:'+r['source_id'],
                         redshift=None if cls=='STAR' else r['z'],reference_source=r.get('label_source','SDSS_DR17_SPECOBJ'))
                selected.append(r)
                if len(selected)>=CFG['sdss_per_class']:break
            status('selecting_sdss',class_name=cls,selected=len(selected),metadata_scanned=offset+len(block))
            if len(selected)>=CFG['sdss_per_class']:break
        assert len(selected)>=CFG['sdss_per_class'],f'Insufficient primary SDSS {cls}'
        verified+=selected
    frozen_write(output,verified);return verified


def obtain(row,alternate_legacy=False):
    from astropy.io import fits
    from spectral_llm.data.native_rendering import read_fits
    from .imaging import store_image
    survey,sid=row['survey'],row['source_id']; dest=RAW/survey/f'{sid}.fits'; result=GEN/'acquisition'/survey/f'{sid}.json'
    if result.exists():
        old=read(result)
        if old.get('selection_sha256') != stable(row):
            result.rename(result.with_name(result.stem+f'.superseded_{time.time_ns()}.json'))
        elif old.get('success'):
            assert sha(ROOT/old['fits'])==old['fits_sha256']; return old
        elif old.get('terminal'):
            if not alternate_legacy:return old
            result.rename(result.with_name(result.stem+f'.prior_route_{time.time_ns()}.json'))
    dest.parent.mkdir(parents=True,exist_ok=True)
    if survey=='LAMOST':urls=[f'https://www.lamost.org/dr11/v2.0/spectrum/fits/{sid}']
    else:
        plate,mjd,fiber=int(row['plate']),int(row['mjd']),int(row['fiberID'])
        name=f'spec-{plate:04d}-{mjd:05d}-{fiber:04d}.fits'
        prefix='sdss/spectro/redux/26' if row['instrument']=='SDSS' else 'eboss/spectro/redux/v5_13_0'
        urls=[f'https://data.sdss.org/sas/dr16/{prefix}/spectra/lite/{plate:04d}/{name}']
        if row['instrument']=='SDSS':
            legacy=[f'https://data.sdss.org/sas/dr16/sdss/spectro/redux/{rerun}/spectra/lite/{plate:04d}/{name}' for rerun in ('103','104')]
            urls=legacy if alternate_legacy else urls+legacy
            # This is the official SEGUE-2 rerun; avoid wasting the first two
            # allowed attempts on routes already known to omit these plates.
            if CFG.get('sdss_legacy_route_by_survey') and str(row.get('sdss_catalog_survey','')).lower()=='segue2':
                urls=legacy+urls[:1]
    error=None
    url=urls[0]
    for attempt in range(CFG['network_attempts']):
        try:
            if not dest.exists():
                url=urls[min(attempt,len(urls)-1)]
                response=requests.get(url,timeout=(15,75));response.raise_for_status();blob=response.content
                if blob[:2]==b'\x1f\x8b':blob=gzip.decompress(blob)
                assert blob.startswith(b'SIMPLE'),'Response is not FITS'
                with fits.open(io.BytesIO(blob)) as h:assert len(h)>1 and h[1].data is not None
                tmp=dest.with_suffix('.tmp');tmp.write_bytes(blob);tmp.replace(dest)
            with fits.open(dest,memmap=False) as h:
                hdr=h[0].header
                if survey=='LAMOST':
                    assert int(hdr['OBSID'])==int(sid)
                    assert hdr['CLASS'].strip()==row['class']
                    if row['class']!='STAR': assert abs(float(hdr['Z'])-row['z'])/(1+row['z'])<=.001
                    ra,dec=float(hdr['RA']),float(hdr['DEC'])
                else:
                    ref=h[2].data[0]
                    assert int(ref['PLATE'])==plate and int(ref['MJD'])==mjd and int(ref['FIBERID'])==fiber
                    assert int(ref['ZWARNING'])==0
                    if row['class']!='QSO':assert str(ref['CLASS']).strip()==row['class']
                    check_z=float(ref['Z'])
                    expected_z=row.get('z_pipe',row['z']) if row['class']=='QSO' else row['z']
                    if row.get('redshift_column')=='Z_NOQSO' and 'Z_NOQSO' in h[2].data.names:
                        check_z=float(ref['Z_NOQSO'])
                    if row['class']!='STAR':assert abs(check_z-expected_z)/(1+abs(expected_z))<=.001,'SDSS catalog/FITS redshift disagreement'
                    ra,dec=float(hdr['PLUG_RA']),float(hdr['PLUG_DEC'])
                from build_catalog_qa import separation
                assert separation(row['ra'],row['dec'],ra,dec)<1.,'FITS/candidate coordinate disagreement'
            if IMAGE_POOL is not None:
                image=IMAGE_POOL.submit(render_download,str(dest.relative_to(ROOT)),survey,sid).result()
            else:
                arr=read_fits(dest,survey); assert arr['valid'].sum()>=500
                # Single-case diagnostic path; pyplot is not thread safe.
                with IMAGE_LOCK: image=store_image(arr,survey+'_'+sid,survey)
            out={**row,**image,'fits':str(dest.relative_to(ROOT)),'fits_sha256':sha(dest),
                 'url':url,'success':True,'attempts':attempt+1,'selection_sha256':stable(row)}
            write(result,out);return out
        except Exception as exc:error=repr(exc)
    out={**row,'success':False,'terminal':True,'error':error,'url':url,'attempts':CFG['network_attempts'],'selection_sha256':stable(row)}
    write(result,out);return out


def download(survey):
    import multiprocessing as mp
    global IMAGE_POOL
    records=select_lamost() if survey=='LAMOST' else select_sdss();out=[]
    with ProcessPoolExecutor(CFG['render_workers'],mp_context=mp.get_context('spawn')) as render_pool,ThreadPoolExecutor(CFG['download_workers']) as pool:
        IMAGE_POOL=render_pool
        futures=[pool.submit(obtain,row) for row in records]
        for n,future in enumerate(as_completed(futures),1):
            out.append(future.result())
            if n%100==0 or n==len(records):status('acquiring_'+survey.lower(),finished=n,total=len(records),failed=sum(not r['success'] for r in out))
    IMAGE_POOL=None
    out.sort(key=lambda r:r['target_id']);write(GEN/f'acquisition/{survey}.json',out)
    return out


def repair_sdss_routes():
    """Recover the same selected SEGUE-2 observations from their official rerun.

    No new object is selected and no reference is changed. The original failed
    manifest is retained; genuinely bad spectra and remaining failures stay out.
    """
    if (GEN/'acquisition/sdss_route_verification.json').exists():return
    rows=read(GEN/'acquisition/SDSS.json');selected={r['target_id']:r for r in read(GEN/'selection/sdss.json')}
    todo=[r for r in rows if not r['success'] and r.get('instrument')=='SDSS' and '404' in r.get('error','')]
    frozen_write(GEN/'acquisition/SDSS.before_route_repair.json',rows)
    repaired={}
    with ThreadPoolExecutor(8) as pool:
        tasks={pool.submit(obtain,selected[r['target_id']],True):r for r in todo}
        for n,future in enumerate(as_completed(tasks),1):
            r=future.result();repaired[r['target_id']]=r
            if n%25==0 or n==len(todo):status('sdss_official_rerun_recovery',finished=n,total=len(todo))
    rows=[repaired.get(r['target_id'],r) for r in rows];write(GEN/'acquisition/SDSS.json',rows)
    write(GEN/'acquisition/sdss_route_verification.json',{'complete':True,'same_selected_objects':True,
          'label_changes':0,'official_legacy_reruns':['103','104'],'attempted_objects':len(todo),'recovered':sum(r['success'] for r in repaired.values()),
          'remaining_failed':sum(not r['success'] for r in rows)})
