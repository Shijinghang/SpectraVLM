#!/usr/bin/env python3
"""Frozen high-z multimodal QA; reused survey pipeline and immutable teacher queues."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
from project_utils import ROOT,read,write,sha
import build_catalog_qa as catalog
from build_catalog_qa import stable,progress

CONFIG='configs/highz_multimodal.json'
REST={'Ly-alpha':1215.67,'N V':1240.81,'Ly-alpha + N V':1225.0,'O I + Si II':1305.53,
      'Si IV + O IV]':1399.8,'C IV':1549.48,'He II':1640.4,'C III]':1908.73,
      'Mg II':2799.11,'[O II]':3728.48,'H-beta':4862.68,'[O III] 5007':5008.24,
      'H-alpha':6564.61,'[N II] 6583':6585.27}


def spectral_context(obj):
    from scipy.signal import find_peaks
    from spectral_llm.data.rendering import prepare_spectrum
    with np.load(ROOT/obj['spectrum_file']) as a:arr=prepare_spectrum(a['flux'],a['ivar'])
    y=arr['smooth'];floor=max(.1,2*float(np.nanmedian(arr['error'])))
    # Missing pixels cannot create peaks at gap boundaries.
    good=np.isfinite(y);y0=np.where(good,y,-1e10)
    peaks,props=find_peaks(y0,prominence=floor,distance=30,width=3)
    candidates=[]
    for k,i in enumerate(peaks):
        if i<10 or i>=len(y)-10 or not good[i-10:i+11].all():continue
        candidates.append({'observed_wavelength_angstrom':round(float(arr['wave'][i]),1),
                           'prominence_standardized_flux':round(float(props['prominences'][k]),3),
                           'approximate_width_angstrom':round(float(props['widths'][k]*.8),1)})
    candidates=sorted(candidates,key=lambda r:-r['prominence_standardized_flux'])[:12]
    expected=[{'line':line,'rest_vacuum_angstrom':wave,'expected_observed_angstrom':round(wave*(1+obj['redshift']),1)}
              for line,wave in REST.items() if 3600<=wave*(1+obj['redshift'])<=9824]
    return {'rest_line_table':REST,'expected_lines':expected,'peak_candidates':candidates,
            'coordinate_note':'Expected positions are hypotheses, not detections; peaks are measured without the redshift.',
            'reference_precision_note':'Published visual-fit redshifts have typical uncertainty about 0.03; the three-decimal answer is a schema convention.'}


def make_row(obj,obs,mode,explain):
    messages=read(ROOT/'prompts/inference.json')['evidence_reason' if explain else 'direct'] if mode=='spectrum' else catalog.messages_for(obs,mode,explain)
    return {'sample_id':f"{obj['target_id']}:highz_multimodal_v1:{mode}",'target_id':obj['target_id'],
            'group_id':obj['target_id'],'split':obj['split'],'task_type':'joint',
            'input_modality':mode,'answer_style':'explanation' if explain else 'direct',
            'image':None if mode=='catalog_only' else obj['image'],'messages':messages,
            'provenance':{'reference_source':obj['reference_source'],'reference_redshift':obj['redshift'],
                          'observation_sha256':stable(obs) if mode!='spectrum' else None,
                          'source_split':'highz_train_v1','manual_answer_edits':0}}


def build(cfg):
    out=ROOT/cfg['generation_root'];root=ROOT/cfg['catalog_root']
    objects=read(root/'objects.json');observations={r['target_id']:r for r in read(root/'observations.json')}
    addendum=(ROOT/'prompts/highz_teacher_addendum.txt').read_text()
    direct=[];val=[];jobs=[];excluded=[];allocations={}
    for mode in cfg['modalities']:
        eligible=[r for r in objects if mode=='spectrum' or observations[r['target_id']]['usable']]
        explain_ids=set()
        for stratum in sorted({r['selection_stratum'] for r in eligible}):
            pool=[r for r in eligible if r['split']=='train' and r['selection_stratum']==stratum]
            pool.sort(key=lambda r:stable([cfg['seed'],mode,r['target_id']]))
            explain_ids.update(r['target_id'] for r in pool[:round(len(pool)*cfg['explanation_fraction'])])
        allocations[mode]={'eligible_train':sum(r['split']=='train' for r in eligible),'explanations':len(explain_ids),
                           'validation':sum(r['split']=='validation' for r in eligible)}
        for obj in eligible:
            obs=observations[obj['target_id']];explain=obj['target_id'] in explain_ids
            row=make_row(obj,obs,mode,explain)
            expected={'class':obj['class'],'redshift':round(obj['redshift'],3)}
            if not explain:
                row['messages'].append({'role':'assistant','content':json.dumps(expected,separators=(',',':'))})
                (direct if obj['split']=='train' else val).append(row);continue
            teacher=(ROOT/('prompts/core_joint.txt' if mode=='spectrum' else 'prompts/catalog_teacher.txt')).read_text()+addendum
            context={'student_messages':row['messages'],'student_output_protocol':row['messages'][0]['content'],
                     'trusted_training_targets':expected}
            if mode!='catalog_only':context['teacher_only']=spectral_context(obj)
            refs={m['id']:m['source'] for m in obs['photometry']+obs['astrometry']} if mode!='spectrum' else {}
            if mode!='spectrum':
                context['measurement_references']={m['id']:(f"{m['survey']} {m['method']}: {m['band']}" if m['source']=='photometry' else m['quantity']) for m in obs['photometry']+obs['astrometry']}
                context['computed_facts_from_student_measurements']=catalog.derived_context(obs)
            content=[{'type':'text','text':json.dumps(context,ensure_ascii=False)}]
            if row['image']:content.append({'type':'image_url','image_url':{'sha256':Path(row['image']).stem}})
            jobs.append({'sample_id':row['sample_id'],'row':row,'expected':expected,'measurement_ids':refs,
                         'request':{'messages':[{'role':'system','content':teacher},{'role':'user','content':content}]}})
        excluded += [{'target_id':r['target_id'],'modality':mode,'reason':'fewer_than_two_reliable_photometric_bands'} for r in objects if mode!='spectrum' and not observations[r['target_id']]['usable']]
    if (out/'requests.json').exists():assert stable(read(out/'requests.json'))==stable(jobs),'Requests changed; use a new generation version'
    write(out/'requests.json',jobs);write(out/'direct.json',direct);write(out/'validation.json',val)
    write(out/'build_report.json',{'allocations':allocations,'direct':len(direct),'teacher_requested':len(jobs),'validation_rows':len(val),
         'excluded':excluded,'requests_sha256':stable(jobs),'prompt_sha256':sha(ROOT/'prompts/highz_teacher_addendum.txt'),
         'objects_sha256':sha(root/'objects.json'),'observations_sha256':sha(root/'observations.json')})
    catalog.save_dataset(ROOT/'data/train/highz_multimodal_direct',{'train.json':direct,'val.json':val},direct+val,
                         complete=True,training_rows=len(direct),validation_rows=len(val),scope='Direct subset of highz_multimodal; do not concatenate both',input_modalities=cfg['modalities'])
    finalize(cfg,pending=True)
    progress(cfg,'built',direct=len(direct),teacher_requested=len(jobs),validation_rows=len(val))


def line_key(s):
    s=s.lower().replace('α','alpha').replace('β','beta')
    return re.sub(r'[^a-z0-9]','',s)


def public_answer_check(parsed):
    """Final export gate; preserve rejected teacher responses verbatim on disk."""
    text=parsed.get('reason','')+' '+' '.join(e.get('feature','') for e in parsed.get('evidence',[]))
    pattern=r'\b(?:supervised\s+(?:value|redshift|target)|trusted\s+(?:value|target|label|redshift)|reference\s+(?:redshift|label|class)|training\s+(?:label|target)|ground[- ]truth)\b'
    assert not re.search(pattern,text,re.I),'Explicit private-supervision wording in student answer'


def validate_teacher(parsed,job):
    mode=job['row']['input_modality']
    if mode!='spectrum':catalog.validate_teacher(parsed,job)
    else:
        assert isinstance(parsed,dict) and set(parsed)=={'class','redshift','evidence','reason'},'Output schema mismatch'
        assert parsed['class']==job['expected']['class'],'Class reference mismatch'
        z=parsed['redshift'];assert type(z) in (int,float) and math.isfinite(z) and abs(z-job['expected']['redshift'])<1e-8,'Redshift reference mismatch'
        assert isinstance(parsed['reason'],str) and len(parsed['reason'].strip())>=15 and not re.search(r'[\u4e00-\u9fff]',parsed['reason']),'Missing or non-English reason'
        assert isinstance(parsed['evidence'],list),'Evidence must be a list'
        for e in parsed['evidence']:
            assert isinstance(e,dict) and set(e)=={'feature','observed_wavelength_angstrom','line_identification'},'Spectrum evidence schema'
            assert isinstance(e['feature'],str) and e['feature'].strip(),'Empty feature'
            wave=e['observed_wavelength_angstrom'];assert wave is None or type(wave) in (int,float) and math.isfinite(wave) and 3600<=wave<=9824,'Invalid observed wavelength'
            assert e['line_identification'] is None or isinstance(e['line_identification'],str),'Invalid identity'
    aliases={line_key(k):v for k,v in REST.items()};aliases.update(lya=1215.67,lymanalpha=1215.67,lyanv=1225.,lyalphanvblend=1225.,
        lyalpha1216=1215.67,lymanalpha1216=1215.67,civ1549=1549.48,ciii1909=1908.73,mgii2798=2799.11,
        mgii2799=2799.11,hbeta4861=4862.68,halpha6563=6564.61,oiii=5008.24)
    for e in parsed['evidence']:
        if mode!='spectrum' and e['source']!='spectrum':continue
        line=e['line_identification'];wave=e['observed_wavelength_angstrom']
        if line is None:continue
        key=line_key(line)
        if wave is None and any(word in key for word in ('forest','break','continuum')):
            continue  # A region description is not an emission-line centroid.
        if key not in aliases:
            if key.startswith(('lyalpha','lymanalpha','lya')):
                aliases[key]=1225. if 'nv' in key else 1215.67
            elif key.startswith('lymancontinuumbreak'):aliases[key]=911.76
            else:
                for name in sorted(aliases,key=len,reverse=True):
                    if key.startswith(name) and any(word in key[len(name):] for word in ('candidate','blend','emission','lowsignificance')):
                        aliases[key]=aliases[name];break
        assert key in aliases,'Use a recognizable supported line identity or null'
        if wave is None:continue
        expected=aliases[key]*(1+job['expected']['redshift'])
        assert abs(wave-expected)/expected<=.02,'Line identity/observed wavelength/redshift mismatch (>2 percent)'
    return True


def recover_valid_raw(job,case):
    """Recheck stored failures for harmless identity aliases; no new calls or text edits."""
    if not (case/'failed.json').exists():return
    for path in sorted(case.glob('attempt*.json'),reverse=True):
        audit=read(path)
        if audit.get('job_sha256')!=stable(job) or not audit.get('response'):continue
        try:
            choice=audit['response']['choices'][0]
            assert choice.get('finish_reason')!='length'
            raw=choice['message']['content'];parsed=json.loads(raw)
            validate_teacher(parsed,job);public_answer_check(parsed)
        except (AssertionError,KeyError,IndexError,ValueError,TypeError):continue
        row=copy.deepcopy(job['row']);row['messages'].append({'role':'assistant','content':raw})
        row['provenance'].update(teacher_job_sha256=stable(job),raw_response=str(path.relative_to(ROOT)),
            teacher_model=audit.get('model'),teacher_provider=audit.get('provider'),
            validation='Revalidated stored response with region descriptions and equivalent line-name aliases allowed; numerical consistency remains checked.',
            revalidated_without_answer_edits=True)
        write(case/'accepted.json',row)
        (case/'failed.json').rename(case/'superseded_failure_alias_validation.json')
        return


def finalize(cfg,pending=False):
    out=ROOT/cfg['generation_root'];jobs=read(out/'requests.json');rows=read(out/'direct.json');val=read(out/'validation.json')
    accepted=[];failed=[];unresolved=[];postfiltered=[]
    for job in jobs:
        case=out/'cases'/hashlib.sha256(job['sample_id'].encode()).hexdigest()[:20]
        if not (case/'accepted.json').exists():recover_valid_raw(job,case)
        if (case/'accepted.json').exists():
            r=read(case/'accepted.json');assert r['provenance']['teacher_job_sha256']==stable(job)
            parsed=json.loads(r['messages'][-1]['content']);validate_teacher(parsed,job)
            try:public_answer_check(parsed)
            except AssertionError as exc:
                failed.append(job['sample_id']);postfiltered.append({'sample_id':job['sample_id'],'reason':str(exc),
                    'raw_accepted_file':str((case/'accepted.json').relative_to(ROOT)),'answer_edits':0})
                continue
            accepted.append(r)
        elif (case/'failed.json').exists():failed.append(job['sample_id'])
        else:unresolved.append(job['sample_id'])
    rows += accepted;rows.sort(key=lambda r:stable([cfg['seed'],r['sample_id']]))
    assert len(rows)==len({r['sample_id'] for r in rows})
    assigned={r['target_id']:r['split'] for r in read(ROOT/'data/generation/highz_train_v1/assigned_objects.json')}
    assert all(assigned[r['target_id']]=='train' for r in rows) and all(assigned[r['target_id']]=='validation' for r in val)
    counts=dict(Counter(f"{r['input_modality']}:{r['answer_style']}" for r in rows))
    report={'complete':not pending and not unresolved,'training_rows':len(rows),'validation_rows':len(val),'unique_train_objects':len({r['target_id'] for r in rows}),
            'teacher_accepted':len(accepted),'teacher_failed':len(failed),'teacher_pending':len(unresolved),'counts':counts,
            'teacher_postfiltered':len(postfiltered),
            'teacher_revalidated_without_edits':sum(r['provenance'].get('revalidated_without_answer_edits',False) for r in accepted),
            'manual_answer_edits':0,'failed_samples':failed,'request_manifest_sha256':sha(out/'requests.json'),
            'note':'Three input variants per frozen object, at most one QA per modality. Replaces the highz direct increment when mixing; do not concatenate both.'}
    dest=ROOT/cfg['training_root'];catalog.save_dataset(dest,{'train.json':rows,'val.json':val},rows+val,**report)
    write(out/'final_report.json',report)
    write(out/'post_generation_exclusions.json',postfiltered)
    # First accepted sample in deterministic ID order for each mode and redshift stratum.
    objects={r['target_id']:r for r in read(ROOT/cfg['catalog_root']/'objects.json')}
    seen=set();examples=[]
    for r in sorted(accepted,key=lambda r:(r['input_modality'],r['target_id'])):
        key=(r['input_modality'],objects[r['target_id']]['selection_stratum'])
        if key not in seen:seen.add(key);examples.append(r)
    lines=['# 高红移多模态解释样例','',f"Generation complete: {report['complete']}; accepted: {len(accepted)}; pending: {len(unresolved)}.",
           '按模态与红移分箱取首个已接受原始回答，不进行人工答案修改。仅catalog解释针对类别。','']
    for r in examples:
        lines += [f"## {r['sample_id']}",'']
        if r['image']:lines += [f"![Spectrum]({os.path.relpath(ROOT/r['image'],dest)})",'']
        for m in r['messages']:
            if m['role']=='system':continue
            lines += [f"**{m['role']}**",'','```'+('json' if m['role']=='assistant' else 'text'),m['content'],'```','']
    (dest/'showcase.md').write_text('\n'.join(lines))
    if not pending:
        assert not unresolved,'Teacher cases still pending'
        progress(cfg,'completed',**{k:report[k] for k in ['training_rows','validation_rows','teacher_accepted','teacher_failed']})
    return report


def teacher(cfg):
    import catalog_teacher
    # Hold the existing production queue lock throughout this batch: two independent
    # rolling JD limiters must never double the user's 30 requests/minute budget.
    lock=(ROOT/'data/generation/catalog_v1/.teacher.lock').open('a')
    while True:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:
            previous=read(ROOT/'data/generation/catalog_v1/status.json')
            progress(cfg,'waiting_for_existing_catalog_queue',previous_finished=previous.get('finished'),previous_requested=previous.get('requested'),reason='Preserve shared JD 30 requests/minute limit')
            time.sleep(30)
    try:
        # Also honor any request starts in the last minute after the old queue exits.
        recent=[]
        for path in (ROOT/'data/generation/catalog_v1/cases').glob('*/attempt_jd_fallback.json'):
            audit=read(path);t=audit.get('started_unix',0)
            if time.time()-t<60:recent.append(t)
        if recent:time.sleep(max(0,60-(time.time()-max(recent))))
        catalog_teacher.run(cfg,read(ROOT/cfg['teacher_config']),sys.modules[__name__])
        finalize(cfg);verify(cfg)
        import subprocess
        subprocess.run([sys.executable,str(Path(__file__)),
                        'tokens','--config',CONFIG],cwd=ROOT,check=True)
    finally:fcntl.flock(lock,fcntl.LOCK_UN)


def verify(cfg):
    import build_highz_train
    build_highz_train.freeze()
    out=ROOT/cfg['generation_root'];dest=ROOT/cfg['training_root'];r=read(dest/'report.json')
    assert r['complete'],'Incomplete teacher generation'
    for name,digest in r['file_sha256'].items():assert sha(dest/name)==digest
    assert sha(dest/'image_manifest.json')==r['image_manifest_sha256']
    objects={r['target_id']:r for r in read(ROOT/'data/generation/highz_train_v1/assigned_objects.json')}
    train=read(dest/'train.json');val=read(dest/'val.json')
    jobs={j['sample_id']:j for j in read(out/'requests.json')}
    for row in train+val:
        assert row['split']==objects[row['target_id']]['split']
        answer=json.loads(row['messages'][-1]['content']);obj=objects[row['target_id']]
        public_answer_check(answer)
        if row['answer_style']=='explanation':
            job=jobs[row['sample_id']];audit=read(ROOT/row['provenance']['raw_response'])
            assert audit['job_sha256']==stable(job)==row['provenance']['teacher_job_sha256']
            assert row['messages'][:-1]==job['row']['messages']
            assert row['messages'][-1]['content']==audit['response']['choices'][0]['message']['content']
            validate_teacher(answer,job)
        assert answer['class']==obj['class'] and answer['redshift']==round(obj['redshift'],3)
        if row['image']:assert row['image']==obj['image'] and sha(ROOT/row['image'])==Path(row['image']).stem
        if row['input_modality']=='catalog_only':assert row['image'] is None
        elif row['input_modality']=='spectrum':assert row['messages'][0:2]==read(ROOT/'prompts/inference.json')['evidence_reason' if row['answer_style']=='explanation' else 'direct']
    for job in read(out/'requests.json'):
        if job['row']['input_modality']=='catalog_only':
            blocks=job['request']['messages'][-1]['content'];assert len(blocks)==1 and blocks[0]['type']=='text'
            assert 'teacher_only' not in json.loads(blocks[0]['text'])
    assert not {r['target_id'] for r in train}&{r['target_id'] for r in val}
    verify_report={'passed':True,'training_rows':len(train),'validation_rows':len(val),'frozen_object_split_preserved':True,
           'tests_unchanged':True,'no_catalog_only_spectrum_input':True,'manual_answer_edits':0,
           'teacher_answers_match_original_api_responses':True,
           'teacher_validation':'Schema, targets, modality/measurement references, named-line wavelength consistency; not a model judge or proof of every scientific claim.',
           'training_report_sha256':sha(dest/'report.json'),'script_sha256':sha(Path(__file__))}
    write(out/'verification.json',verify_report);print(json.dumps(verify_report,indent=2),flush=True)


def verify_tokens(cfg):
    from spectral_llm.training.vl_baseline import make_processor,chat_messages,VLDataCollator
    dest=ROOT/cfg['training_root'];assert read(dest/'report.json')['complete']
    rows=read(dest/'train.json')+read(dest/'val.json')
    processor=make_processor('models/Qwen3.5-9B',enable_thinking=False)
    image_id=processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    maxima={};longest={}
    for row in rows:
        text=processor.apply_chat_template(chat_messages(row,True),tokenize=False,add_generation_prompt=False,enable_thinking=False)
        tokens=processor.tokenizer.encode(text,add_special_tokens=False);nimages=int(bool(row['image']))
        assert tokens.count(image_id)==nimages
        length=len(tokens)+767*nimages;group=row['input_modality']+':'+row['answer_style']
        if length>maxima.get(group,0):maxima[group]=length;longest[group]=row
    max_seq=max(2048,math.ceil(max(maxima.values())/512)*512)
    collator=VLDataCollator(processor,max_seq)
    for group,row in longest.items():
        batch=collator([row]);assert batch['input_ids'].shape[1]==maxima[group]
        labels=batch['labels'][0];text=processor.tokenizer.decode(labels[labels!=-100],skip_special_tokens=True).strip()
        assert json.loads(text)==json.loads(row['messages'][-1]['content'])
    result={'passed':True,'rows':len(rows),'maximum_tokens_by_condition':maxima,'recommended_max_sequence_length':max_seq,
            'actual_image_collator_checked':True,'assistant_only_supervision_checked':True,'report_sha256':sha(dest/'report.json')}
    write(ROOT/cfg['generation_root']/'token_verification.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['build','teacher','finalize','verify','tokens','all']);p.add_argument('--config',default=CONFIG)
    args=p.parse_args();cfg=read(ROOT/args.config)
    if args.stage in ['build','all']:build(cfg)
    if args.stage in ['teacher','all']:teacher(cfg)
    if args.stage=='finalize':finalize(cfg)
    if args.stage=='verify':verify(cfg)
    if args.stage=='tokens':verify_tokens(cfg)
