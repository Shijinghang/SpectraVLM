"""Fixed-survey catalog matching for the selected LAMOST objects."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import math
import time
import pandas as pd
import requests
from project_utils import ROOT, read, write, sha
import build_catalog_qa as base
from .common import CFG, GEN, clean, status, stable

CAT = GEN/'catalog'


def configuration():
    cfg = read(ROOT/'configs/catalog_qa.json')
    cfg.update(catalog_root=str(CAT.relative_to(ROOT)), generation_root=str(CAT.relative_to(ROOT)),
               external_counterpart_splits=str((CAT/'existing_counterparts.json').relative_to(ROOT)))
    return cfg


def prepare():
    if (CAT/'objects.json').exists():return
    records=[r for r in read(GEN/'acquisition/LAMOST.json') if r['success'] and r.get('catalog_modality')]
    objects=[]
    for r in records:
        objects.append({'target_id':int(r['source_id']),'split':r['split'], 'ra':r['ra'],'dec':r['dec'],
                        'modality':r['catalog_modality'],'class':r['class'],'redshift':r['redshift'],
                        'reference_source':r['reference_source'],'image':r['image']})
    write(CAT/'objects.json',objects)
    associations=[]
    for p in [ROOT/'data/catalogs/multisurvey_v1/observations.json', ROOT/'data/catalogs/highz_multimodal_v1/observations.json']:
        if not p.exists():continue
        for row in read(p):
            for survey, match in row.get('matches',{}).items():
                if match.get('status')=='matched':
                    associations.append({'survey':survey,'source_id':str(match['source_id']),
                                         'split':'val' if row['split']=='validation' else row['split']})
    write(CAT/'existing_counterparts.json',associations)
    write(CAT/'config.json',configuration())


def legacy():
    objects=read(CAT/'objects.json')
    cols=['ra','dec','type','ebv','release','ref_epoch','pmra','pmdec','pmra_ivar','pmdec_ivar']
    for b in ['g','r','z','w1','w2']:cols += ['flux_'+b,'flux_ivar_'+b,'mw_transmission_'+b]
    cols += ['wisemask_w1','wisemask_w2']
    for b in ['g','r','z']:cols += ['nobs_'+b,'fracmasked_'+b,'fracflux_'+b,'allmask_'+b]
    def query_rows(rows,cache):
        meta=cache.with_suffix('.json')
        terms=[f'q3c_radial_query(ra,dec,{r["ra"]:.10f},{r["dec"]:.10f},{5/3600:.12f})' for r in rows]
        query='SELECT '+','.join(cols)+' FROM ls_dr9.tractor WHERE brick_primary = 1 AND ('+' OR '.join(terms)+')'
        if cache.exists() and meta.exists() and read(meta).get('success'):
            audit=read(meta)
            assert audit['response_sha256']==sha(cache) and audit['request_sha256']==stable(query)
            return pd.read_csv(cache)
        for attempt in range(2):
            try:
                response=requests.get('https://datalab.noirlab.edu/query/query',params={
                    'sql':query,'ofmt':'csv','async':'false'},
                    headers={'X-DL-AuthToken':'anonymous.0.0.anon_access'},timeout=180)
                response.raise_for_status(); frame=pd.read_csv(io.StringIO(response.text))
                assert set(cols)<=set(frame.columns),'Unexpected Legacy TAP schema'
                cache.parent.mkdir(parents=True,exist_ok=True);cache.write_text(response.text)
                write(meta,{'success':True,'request_sha256':stable(query),'response_sha256':sha(cache),'rows':len(frame)})
                return frame
            except Exception as exc:
                write(meta,{'success':False,'error':repr(exc),'attempt':attempt+1})
                if attempt:raise

    def one(task):
        offset,rows=task; cache=CAT/f'raw/legacy/{offset:06d}.csv';meta=cache.with_suffix('.json')
        # On recovery, do not repeat a large query already known to fail twice.
        prior_failure=meta.exists() and not read(meta).get('success')
        if not prior_failure:
            try:return query_rows(rows,cache)
            except Exception:
                if len(rows)<=10:raise
        if meta.exists() and not read(meta).get('success'):
            history=CAT/f'raw/legacy_failed/{offset:06d}_{time.time_ns()}.json'
            write(history,read(meta))
        # Only batch size changes. Every coordinate, radius, column and quality
        # rule is identical; an unavailable query is never treated as no match.
        frames=[];sources=[]
        for j in range(0,len(rows),10):
            subcache=CAT/f'raw/legacy_split/{offset:06d}_{j:02d}.csv'
            frames.append(query_rows(rows[j:j+10],subcache))
            sources.append({'path':str(subcache.relative_to(ROOT)),'sha256':sha(subcache)})
        combined=pd.concat(frames,ignore_index=True)
        terms=[f'q3c_radial_query(ra,dec,{r["ra"]:.10f},{r["dec"]:.10f},{5/3600:.12f})' for r in rows]
        query='SELECT '+','.join(cols)+' FROM ls_dr9.tractor WHERE brick_primary = 1 AND ('+' OR '.join(terms)+')'
        cache.parent.mkdir(parents=True,exist_ok=True);combined.to_csv(cache,index=False)
        write(meta,{'success':True,'request_sha256':stable(query),'response_sha256':sha(cache),
                    'rows':len(combined),'recovered_by_subqueries':sources,'same_coordinates_radius_columns':True})
        return combined

    tasks=[(i,objects[i:i+50]) for i in range(0,len(objects),50)]; frames=[];errors=[]
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(one,t) for t in tasks]
        for n,f in enumerate(as_completed(futures),1):
            try:frames.append(f.result())
            except Exception as exc:errors.append({'error':repr(exc)[:1000]})
            status('catalog_legacy',finished=n,total=len(tasks),failed=len(errors))
    write(CAT/'legacy_query_failures.json',errors)
    assert not errors, 'Legacy requests remain unavailable; successful query caches retained for recovery'
    allrows=pd.concat(frames,ignore_index=True).drop_duplicates(['ra','dec','release'])
    from scipy.spatial import cKDTree
    from .acquisition import xyz
    coords=xyz(allrows.ra.to_numpy(),allrows.dec.to_numpy());tree=cKDTree(coords) if len(coords) else None
    matched=[];audits=[]
    for obj in objects:
        point=xyz([obj['ra']],[obj['dec']])[0]
        indices=tree.query_ball_point(point,2*math.sin(math.radians(5/3600)/2)) if tree else []
        candidates=[]
        for i in indices:
            r=clean(allrows.iloc[i].to_dict());dist=base.separation(obj['ra'],obj['dec'],r['ra'],r['dec'])
            candidates.append((dist,r))
        candidates.sort(key=lambda r:r[0]);audit={'target_id':obj['target_id'],'status':'no_counterpart','candidates':len(candidates)}
        if candidates:
            dist,r=candidates[0];audit.update(separation_arcsec=dist,status='matched')
            if dist>1:audit['status']='outside_acceptance_radius'
            elif len(candidates)>1 and candidates[1][0]-dist<.5:audit['status']='ambiguous'
            else:
                r.update(targetid=obj['target_id'],morphtype=r.pop('type'))
                for b in ['g','r','z','w1','w2']:
                    r['phot_valid_'+b]=r.get('flux_'+b) is not None and r.get('flux_ivar_'+b) is not None and min(r['flux_'+b],r['flux_ivar_'+b])>0
                matched.append(r)
        audits.append(audit)
    # normalize() intentionally accepts targets without a Legacy counterpart;
    # their PS1/SDSS measurements remain explicitly uncorrected if E(B-V) absent.
    import pyarrow as pa
    import pyarrow.parquet as pq
    if matched:table=pa.Table.from_pylist(matched)
    else:table=pa.table({'targetid':pa.array([],type=pa.int64())})
    pq.write_table(table,CAT/'legacy_subset.parquet')
    write(CAT/'legacy_matching.json',audits)


def run():
    prepare();cfg=configuration()
    if not (CAT/'fetch_report.json').exists() or not read(CAT/'fetch_report.json')['complete']:base.fetch(cfg)
    if not (CAT/'legacy_subset.parquet').exists():legacy()
    if not (CAT/'observations.json').exists():base.normalize(cfg)
    observations=read(CAT/'observations.json')
    # Store the coordinates with normalized data for future cross-release dedup.
    objects={r['target_id']:r for r in read(CAT/'objects.json')}
    for row in observations:
        row.update(ra=objects[row['target_id']]['ra'],dec=objects[row['target_id']]['dec'])
    write(CAT/'observations.json',observations)
    write(CAT/'complete.json',{'complete':True,'objects':len(observations),'usable':sum(r['usable'] for r in observations),
          'observations_sha256':sha(CAT/'observations.json'),'config_sha256':sha(CAT/'config.json')})
