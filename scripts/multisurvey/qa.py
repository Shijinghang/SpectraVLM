"""Unedited teacher answers, full deterministic checks and independent reviews."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import base64
import copy
import fcntl
import json
import math
from pathlib import Path
import random
import re
import threading
import time
import numpy as np
import requests
from project_utils import ROOT, read, write, sha
from generate_qa import key, Limiter
import build_catalog_qa as catalog_base
from .common import CFG, GEN, TRAIN, TEST, CLASSES, clean, status, stable, images, student_system, jsonl, append

LINES={'Ly-alpha':1215.67,'N V':1240.81,'Si IV + O IV]':1399.8,'C IV':1549.06,
       'He II':1640.4,'C III]':1908.73,'Mg II':2799.11,'[O II]':3728.48,
       'Ca K':3934.78,'Ca H':3969.59,'H-delta':4102.89,'H-gamma':4341.68,
       'H-beta':4862.68,'[O III] 4959':4960.30,'[O III] 5007':5008.24,
       'H-alpha':6564.61,'[N II]':6585.27,'[S II] 6716':6718.29,'[S II] 6731':6732.67}
TOKENIZER=None
TOKENIZER_LOCK=threading.Lock()


def conservative_tokens(row,answer):
    global TOKENIZER
    if TOKENIZER is None:
        with TOKENIZER_LOCK:
            if TOKENIZER is None:
                from tokenizers import Tokenizer
                TOKENIZER=Tokenizer.from_file(str(ROOT/'models/Qwen3.5-9B/tokenizer.json'))
                TOKENIZER.no_truncation();TOKENIZER.no_padding()
    messages=row['messages'][:-1] if row['messages'][-1]['role']=='assistant' else row['messages']
    text=[m['content'] for m in messages]+[json.dumps(answer,ensure_ascii=False)]
    # Upper bound: Qwen role/turn/thinking delimiters and image label wrappers;
    # exact processor/collator lengths are independently checked before training.
    return sum(len(TOKENIZER.encode(t,add_special_tokens=False).ids) for t in text)+32*len(text)+780*len(images(row))+20


def line_rest(name):
    value=str(name).lower().replace('α','alpha').replace('β','beta').replace('γ','gamma').replace('δ','delta')
    value=re.sub(r'[^a-z0-9]','',value)
    aliases={'lya':1215.67,'lyalpha':1215.67,'civ':1549.06,'ciii':1908.73,'mgii':2799.11,
             'hbeta':4862.68,'halpha':6564.61,'hgamma':4341.68,'hdelta':4102.89,
             'oiii5007':5008.24,'oiii5008':5008.24,'oiii4959':4960.30,'oiii4960':4960.30,'oii':3728.48}
    aliases.update({re.sub(r'[^a-z0-9]','',k.lower()):v for k,v in LINES.items()})
    return aliases.get(value)


def strict_json(text):
    text=text.strip()
    if text.startswith('```'):text=re.sub(r'^```(?:json)?\s*|\s*```$', '', text)
    def pairs(items):
        result={}
        for k,v in items:
            if k in result:raise ValueError('Duplicate JSON field')
            result[k]=v
        return result
    return json.loads(text,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))


def make_new_rows():
    rows=[];obs={int(r['target_id']):r for r in read(GEN/'catalog/observations.json')}
    excluded=[]
    for obj in read(GEN/'acquisition/LAMOST.json'):
        if not obj['success'] or obj['split']=='test':continue
        for mode in ['spectrum']+([obj['catalog_modality']] if obj.get('catalog_modality') else []):
            observation=obs.get(int(obj['source_id'])) if mode!='spectrum' else None
            if mode!='spectrum' and not (observation and observation['usable']):
                excluded.append({'target_id':obj['target_id'],'modality':mode,'reason':'fewer_than_two_reliable_bands'});continue
            style=obj['answer_style'] if mode=='spectrum' else obj.get('catalog_answer_style','direct')
            if obj['split']!='train':style='direct'
            explain=style=='explanation';prompt='Identify the object class and estimate its '+('photometric redshift.' if mode=='catalog_only' else 'redshift.')
            if explain:prompt+=' Explain the observational basis for your assessment.'
            if observation:prompt=catalog_base.catalog_text(observation)+'\n\n'+prompt
            target={'class':obj['class'],'redshift':None if obj['class']=='STAR' else round(obj['redshift'],3)}
            row={'sample_id':obj['target_id']+':'+mode,'target_id':obj['target_id'],'group_id':obj['group_id'],
                 'survey':'LAMOST','split':obj['split'],'task_type':'joint','input_modality':mode,
                 'answer_style':style,'image':None if mode=='catalog_only' else obj['image'],
                 'messages':[{'role':'system','content':student_system(explain,mode)},{'role':'user','content':prompt}],
                 'provenance':{'reference_source':obj['reference_source'],'reference_redshift_full_precision':obj['redshift'],
                               'fits':obj['fits'],'fits_sha256':obj['fits_sha256'],'manual_answer_edits':0}}
            if not explain:row['messages'].append({'role':'assistant','content':json.dumps(target,separators=(',',':'))})
            rows.append({'row':row,'targets':target,'observation':observation,'origin':'new',
                         'source':{'kind':'fits','source':{'fits':obj['fits'],'survey':'LAMOST','sha256':obj['fits_sha256']},'epoch':'single'}})
    write(GEN/'qa/new_rows.json',rows);write(GEN/'qa/catalog_excluded.json',excluded)
    return rows


def existing_items():
    mapping={r['image']:r for r in jsonl(GEN/'render/image_map.jsonl')};result=[];excluded=[];regenerate=[]
    observations={}
    for p in [ROOT/'data/catalogs/multisurvey_v1/observations.json',ROOT/'data/catalogs/highz_multimodal_v1/observations.json']:
        if p.exists():observations.update({str(r['target_id']):r for r in read(p)})
    for split in ('train','val'):
        for source in read(GEN/'existing'/f'{split}.json'):
            row=copy.deepcopy(source);row.setdefault('input_modality','spectrum')
            row.setdefault('survey','SDSS/DESI' if row['task_type']=='changing_look_Hbeta' else 'DESI')
            row.setdefault('group_id',row['target_id'])
            requires_regeneration=False
            try:answer=strict_json(row['messages'][-1]['content'])
            except (ValueError,TypeError) as exc:
                duplicates=[]
                def pairs(items):
                    obj={}
                    for k,v in items:
                        if k in obj:duplicates.append((k,obj[k]==v))
                        obj[k]=v
                    return obj
                try:
                    answer=json.loads(row['messages'][-1]['content'],object_pairs_hook=pairs,
                                      parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
                    assert isinstance(answer,dict) and 'reason' in answer
                    assert not any(k in ('class','redshift','bal','changing_look','transition') and not same for k,same in duplicates)
                except (ValueError,TypeError,AssertionError):
                    excluded.append({'sample_id':row['sample_id'],'reason':'Malformed or conflicting original JSON; no target chosen manually'});continue
                # The malformed raw answer remains untouched. Only its unambiguous
                # supervised target fields guide a new, independently generated answer.
                requires_regeneration=True
                regenerate.append({'sample_id':row['sample_id'],'reason':str(exc),'duplicates':duplicates})
            row['answer_style']='explanation' if 'reason' in answer else 'direct'
            # Make the CL type/enum contract explicit at training time as well.
            if row['task_type']=='changing_look_Hbeta':
                row['messages'][0]['content']+=' changing_look is a JSON boolean; transition is exactly turn_on, turn_off, no_change or uncertain.'
            result.append({'row':row,'targets':{k:answer[k] for k in ('class','redshift','bal','changing_look','transition') if k in answer},
                           'origin':'existing','observation':observations.get(str(row['target_id'])) if row['input_modality']!='spectrum' else None,
                           'original_answer':answer,'requires_regeneration':requires_regeneration,
                           'source':mapping.get(images(row)[0]) if images(row) else None})
    write(GEN/'qa/ingestion_excluded.json',excluded);write(GEN/'qa/ingestion_regenerate.json',regenerate)
    return result


def visual_context(item):
    if not images(item['row']):return {}
    src=item.get('source')
    if not src:return {}
    cache=GEN/'qa/visual_context'/f'{Path(images(item["row"])[0]).stem}.json'
    if cache.exists():return read(cache)
    from .imaging import load_job
    from scipy.signal import find_peaks
    arrays,_=load_job(src);arr=arrays[src.get('epoch','single')]
    w,y,v,good=[arr[k] for k in ('wave','smooth','ivar','valid')]
    error=float(np.median(1/np.sqrt(v[good])));candidates=[]
    from spectral_llm.data.native_rendering import segments
    for lo,hi in segments(w,good):
        if hi-lo<5:continue
        for sign in (-1,1):
            peaks,props=find_peaks(sign*y[lo:hi],prominence=max(error*2,np.ptp(y[lo:hi])*.025),distance=3,width=1)
            for i,p in enumerate(peaks):
                center=lo+int(p)
                candidates.append({'center_angstrom':round(float(w[center]),2),
                                   'kind':'peak' if sign==1 else 'dip',
                                   'prominence':round(float(props['prominences'][i]),5)})
    candidates=sorted(candidates,key=lambda r:r['prominence'],reverse=True)[:30]
    result={'coverage_angstrom':[float(w[good].min()),float(w[good].max())],
            'unidentified_candidates':candidates,'note':'Candidates are not line detections or labels.'}
    write(cache,result);return result


def expected_context(item):
    z=item['targets'].get('redshift')
    if z is None and item['row']['task_type'] in ('bal','changing_look_Hbeta'):
        # Extension targets contain verified formula-bearing old supervision.
        old=item.get('original_answer') or strict_json(item['row']['messages'][-1]['content'])
        eq=re.search(r'(\d+(?:\.\d+)?)\s*[×*]\s*\(\s*1\s*\+\s*(\d+(?:\.\d+)?)\s*\)',old.get('reason',''))
        if eq:z=float(eq[2])
    if z is None:return {}
    return {'redshift':z,'expected_lines':[{'line':line,'rest_angstrom':rest,
             'expected_observed_angstrom':round(rest*(1+z),2),
             'calculation':f'{rest} * (1 + {z}) = {rest*(1+z):.2f}'} for line,rest in LINES.items()],
            'warning':'Calculated positions only. Do not treat as observed evidence.'}


def evidence_fields(item):
    if item['origin']=='existing':
        old=item.get('original_answer') or strict_json(item['row']['messages'][-1]['content'])
        if old.get('evidence'):return set(old['evidence'][0])
        if item['row']['task_type'] in ('bal','changing_look_Hbeta'):
            return {'line','observed_range_angstrom','observation'}
        if item['row'].get('input_modality','spectrum')=='spectrum':
            return {'feature','observed_wavelength_angstrom','line_identification'}
    return {'source','measurements','feature','observed_wavelength_angstrom','line_identification'}


def validate_answer(answer,item):
    assert isinstance(answer,dict)
    target=item['targets'];assert set(answer)==set(target)|{'evidence','reason'},'Answer fields differ from task'
    for k,v in target.items():
        if k=='redshift' and v is not None:
            assert type(answer[k]) in (int,float) and math.isfinite(answer[k]) and abs(answer[k]-v)<1e-8,f'Changed supervised target: {k}'
        else:assert answer[k]==v and type(answer[k]) is type(v),f'Changed supervised target: {k}'
    assert isinstance(answer['reason'],str) and len(answer['reason'].strip())>20
    assert not re.search(r'[\u4e00-\u9fff]',answer['reason']),'Answer must be English'
    assert isinstance(answer['evidence'],list)
    mode=item['row'].get('input_modality','spectrum');allowed_refs=set()
    if item.get('observation'):allowed_refs={m['id'] for m in item['observation']['photometry']+item['observation']['astrometry']}
    fields=evidence_fields(item)
    coverage=(item.get('visual') or {}).get('coverage_angstrom')
    for e in answer['evidence']:
        assert isinstance(e,dict)
        assert set(e)==fields,'Evidence schema changed'
        assert isinstance(e.get('feature',e.get('observation')),str)
        line_name=e.get('line_identification',e.get('line'))
        assert line_name is None or isinstance(line_name,str)
        if 'source' in e:
            assert e['source'] in ('spectrum','photometry','astrometry')
            assert isinstance(e['measurements'],list) and isinstance(e.get('feature'),str)
            if e['source']=='spectrum':
                assert mode!='catalog_only' and not e['measurements']
            else:
                assert mode!='spectrum' and e['measurements']
                assert e.get('observed_wavelength_angstrom') is None and e.get('line_identification') is None
        if mode=='catalog_only':
            assert e.get('source') in ('photometry','astrometry'),'Unavailable spectrum used'
            assert e.get('observed_wavelength_angstrom') is None and e.get('line_identification') is None
        if item.get('observation'):
            assert set(e.get('measurements',[]))<=allowed_refs,'Unknown catalog measurement'
        position=e.get('observed_wavelength_angstrom')
        if position is not None:
            assert type(position) in (int,float) and math.isfinite(position)
            if coverage:assert coverage[0]<=position<=coverage[1],'Evidence outside wavelength coverage'
        interval=e.get('observed_range_angstrom')
        if interval is not None:
            assert len(interval)==2 and all(type(t) in (int,float) and math.isfinite(t) for t in interval) and interval[0]<=interval[1]
            if coverage:assert coverage[0]<=interval[0]<=interval[1]<=coverage[1]
        line=e.get('line_identification',e.get('line'))
        z=target.get('redshift')
        if z is None and item['row'].get('task_type')=='changing_look_Hbeta':z=expected_context(item).get('redshift')
        rest=line_rest(line) if line else None
        if rest and position and z is not None:
            expected=rest*(1+z)
            assert abs(position-expected)/expected<=.02,'Line/redshift contradiction'
        if rest and interval is not None and z is not None and item['row'].get('task_type')=='changing_look_Hbeta':
            expected=rest*(1+z)
            assert interval[0]-.02*expected<=expected<=interval[1]+.02*expected,'Changing-look line region contradicts redshift'
    reason=answer['reason']
    for a,b,c in re.findall(r'(\d+(?:\.\d+)?)\s*[×*]\s*\(\s*1\s*\+\s*(\d+(?:\.\d+)?)\s*\)\s*(?:=|≈)\s*(\d+(?:\.\d+)?)',reason):
        assert abs(float(c)-float(a)*(1+float(b)))<=1.0,'Incorrect wavelength arithmetic'
    assert not re.search(r'trusted (?:target|label)|teacher.only|training target|reference label',reason,re.I),'Private target cited as evidence'
    if mode=='catalog_only':
        for match in re.finditer(r'\b(?:redshift|z\s*[=≈])\s*(?:of|is|near|about|approximately|=|:)?\s*\d',reason,re.I):
            if match.group().lower().startswith('z') and re.search(r'[A-Za-z]\s*[-−–]\s*$',reason[:match.start()]):continue
            if match.group().lower().startswith('z') and item.get('observation'):
                numeric=re.match(r'\d+(?:\.\d+)?',reason[match.end()-1:])
                values=[m['magnitude'] for m in item['observation']['photometry'] if m['band']=='z']
                if numeric and any(abs(float(numeric[0])-v)<.025 for v in values):continue
            raise AssertionError('Catalog-only redshift explanation')
    if item.get('observation'):
        text=reason+' '+' '.join(e.get('feature','') for e in answer['evidence'])
        byband={m['band'].lower():m for m in item['observation']['photometry']}
        for match in re.finditer(r'\b(w1|w2|u|g|r|i|z|y)\s*[-−–]\s*(w1|w2|u|g|r|i|z|y)\s*(?:=|≈|is|of)\s*([+−-]?\d+(?:\.\d+)?)',text,re.I):
            a,b,value=match.groups();a,b=a.lower(),b.lower()
            if a in byband and b in byband:
                x,y=byband[a],byband[b]
                if x['extinction_state']==y['extinction_state']:
                    assert abs(float(value.replace('−','-'))-(x['magnitude']-y['magnitude']))<=.025,'Incorrect quoted color'
        for match in re.finditer(r'\b(w1|w2|u|g|r|i|z|y)\s+(?:is\s+)?(?:brighter|has\s+(?:a\s+)?larger\s+f_nu)\s+than\s+(w1|w2|u|g|r|i|z|y)\b',text,re.I):
            a,b=[x.lower() for x in match.groups()]
            if a in byband and b in byband:
                assert byband[a]['magnitude']<byband[b]['magnitude'],'Magnitude/flux direction reversed'
    if item['row'].get('messages'):
        assert conservative_tokens(item['row'],answer)<=4096,'Answer exceeds conservative untruncated context budget'
    return True


class Teacher:
    def __init__(self):
        api=read(ROOT/CFG['teacher_config']);self.providers=[api,api['fallback']]
        self.keys=[key(p) for p in self.providers]
        self.limiters=[Limiter(p['requests_per_minute']) if p.get('requests_per_minute') else None for p in self.providers]
        self.blocked=[False,False];self.jd_slots=threading.Semaphore(5)
        self.http=threading.local()
        # Restore the rolling minute budget, even when resuming in a new process.
        now=time.time();recent=[]
        for p in (GEN/'qa/calls').glob('*/attempt_1*.json'):
            a=read(p)
            if now-a.get('started_unix',0)<60:recent.append(a['started_unix'])
        self.limiters[1].starts.extend(time.monotonic()-(now-t) for t in sorted(recent))

    def http_session(self,index):
        # Reuse connections within each worker. A separate session per thread
        # avoids sharing mutable requests state between concurrent API calls.
        if not hasattr(self.http,'sessions'):self.http.sessions={}
        if index not in self.http.sessions:
            session=requests.Session()
            session.trust_env=self.providers[index].get('trust_env',True)
            self.http.sessions[index]=session
        return self.http.sessions[index]

    def request(self,job_id,messages,validator):
        folder=GEN/'qa/calls'/stable(job_id)[:24];fingerprint=stable(messages)
        accepted=folder/'accepted.json'
        if accepted.exists():
            a=read(accepted);assert a['request_sha256']==fingerprint;validator(a['content']);return a
        # A useful original student answer must not be thrown away solely because
        # an API omitted the optional teacher-only envelope. Revalidate cached raw
        # responses, without changing them or making another paid call.
        for path in sorted(folder.glob('attempt*.json')):
            a=read(path)
            if a.get('request_sha256')!=fingerprint or not a.get('response'):continue
            body=a['response']
            try:
                assert body['choices'][0].get('finish_reason')!='length'
                obj=strict_json(body['choices'][0]['message']['content']);validator(obj)
            except (AssertionError,ValueError,TypeError,KeyError):continue
            recovered={**a,'accepted':True,'content':obj,'recovered_from_unchanged_raw_response':str(path.relative_to(ROOT))}
            write(accepted,recovered);return recovered
        if (folder/'failed.json').exists():return None
        write(folder/'request.json',{'job_id':job_id,'messages':messages,'request_sha256':fingerprint})
        # An independent fallback executor prevents JD's RPM wait from occupying
        # the 50 primary worker slots; call_async() handles queue transitions.
        return self.attempt(job_id,messages,validator,0)

    def attempt(self,job_id,messages,validator,index):
        folder=GEN/'qa/calls'/stable(job_id)[:24];fingerprint=stable(messages);path=folder/f'attempt_{index}.json'
        if path.exists():
            old=read(path);assert old['request_sha256']==fingerprint
            if old.get('accepted'):
                validator(old['content']);write(folder/'accepted.json',old);return old
            if not old.get('service_blocked'):return 'fallback' if index==0 else None
            path.rename(path.with_name(f'{path.stem}_blocked_{time.time_ns()}.json'))
        if self.blocked[index]:return 'fallback' if index==0 else 'pending'
        p=self.providers[index]
        if self.limiters[index]:self.limiters[index].wait()
        if self.blocked[index]:return 'fallback' if index==0 else 'pending'
        audit={'job_id':job_id,'request_sha256':fingerprint,'started_unix':time.time(),'provider':p['provider'],
               'model':p['model'],'accepted':False}
        write(path,audit)
        payload={'model':p['model'],'messages':copy.deepcopy(messages),'stream':False,
                 'max_completion_tokens':9000,'reasoning_effort':'high'}
        for message in payload['messages']:
            if isinstance(message['content'],list):
                for block in message['content']:
                    if block['type']=='image_url' and 'path' in block['image_url']:
                        image=ROOT/block['image_url']['path'];assert sha(image)==block['image_url']['sha256']
                        block['image_url']={'url':'data:image/png;base64,'+base64.b64encode(image.read_bytes()).decode()}
        try:
            response=self.http_session(index).post(p['endpoint'],headers={'Authorization':'Bearer '+self.keys[index],
                                   'User-Agent':p.get('user_agent','OpenAI/Python')},json=payload,timeout=(20,360))
            audit.update(status_code=response.status_code)
            if not response.ok:
                text=response.text
                for secret in self.keys:text=text.replace(secret,'[REDACTED]')
                audit['http_error_body']=text[:20000]
            if response.status_code in (401,402,403):
                self.blocked[index]=True;audit['service_blocked']=True
            response.raise_for_status();body=response.json();audit['response']=body
            assert body['choices'][0].get('finish_reason')!='length','Truncated teacher output'
            raw=body['choices'][0]['message']['content'];obj=strict_json(raw);validator(obj)
            audit.update(accepted=True,content=obj,finished_unix=time.time());write(path,audit);write(folder/'accepted.json',audit);return audit
        except Exception as exc:
            error=str(exc)
            for secret in self.keys:error=error.replace(secret,'[REDACTED]')
            audit.update(error=error,finished_unix=time.time());write(path,audit)
            return 'fallback' if index==0 else 'pending' if audit.get('service_blocked') else None

    def batch(self,jobs,label):
        results={};total=len(jobs)
        with ThreadPoolExecutor(50) as primary,ThreadPoolExecutor(5) as fallback:
            futures={primary.submit(self.request,*j):j for j in jobs}
            while futures:
                done,_=wait(futures,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    job=futures.pop(future);answer=future.result()
                    if answer=='fallback':futures[fallback.submit(self.attempt,*job,1)]=job;continue
                    if answer is None:write(GEN/'qa/calls'/stable(job[0])[:24]/'failed.json',{'job_id':job[0],'policy':'one primary plus one fallback; discard'})
                    results[job[0]]=answer
                status(label,finished=len(results),total=total,valid_responses=sum(isinstance(r,dict) for r in results.values()),
                       review_usable=sum(isinstance(r,dict) and r['content'].get('usable',False) for r in results.values()),
                       failed=sum(r is None for r in results.values()),pending=sum(r=='pending' for r in results.values()))
        assert all(r!='pending' for r in results.values()),'Credential/balance blocked: resume pending queue after service recovery'
        return results


def contents(row):
    # Include a single copy of each image; text preserves the actual student
    # turns, including the gold-supervised prior turn in multi-turn training.
    blocks=[{'type':'text','text':json.dumps(row['messages'][:-1] if row['messages'][-1]['role']=='assistant' else row['messages'],ensure_ascii=False)}]
    for i,path in enumerate(images(row)):
        blocks += [{'type':'text','text':f'Image {chr(65+i)}'},{'type':'image_url','image_url':{'path':path,'sha256':Path(path).stem}}]
    return blocks


def generation_job(item,revision=0):
    item=copy.deepcopy(item);item['visual']=visual_context(item)
    expected=expected_context(item)
    old=(item.get('original_answer') or strict_json(item['row']['messages'][-1]['content'])) if item['origin']=='existing' else None
    fields=sorted(evidence_fields(item))
    packet={'private_targets':item['targets'],'task':item['row']['task_type'],'required_evidence_fields':fields,
            'measured_context':item['visual'],'expected_positions_not_detections':expected}
    if item.get('observation'):
        packet['measurement_references']={m['id']:m for m in item['observation']['photometry']+item['observation']['astrometry']}
        packet['computed_catalog_facts']=catalog_base.derived_context(item['observation'])
    prompt=(ROOT/'prompts/multisurvey_teacher.txt').read_text()
    if revision:prompt+='\nPrevious batch had substantive errors. Recheck every claimed visual feature and numerical direction; use limited or empty evidence rather than guessing.'
    messages=[{'role':'system','content':prompt+'\nPrivate construction context:\n'+json.dumps(packet,ensure_ascii=False)},
              {'role':'user','content':contents(item['row'])}]
    def validator(obj):
        if set(obj)=={'answer','quality'}:
            assert type(obj['quality']['usable']) is bool
            assert obj['quality']['usable'],'Teacher judged observations incompatible'
        validate_answer(student_answer(obj),item)
    return f'generate:{revision}:{item["row"]["sample_id"]}:{stable(messages)[:16]}',messages,validator


def review_job(item,answer,tag):
    blocks=contents(item['row'])+[{'type':'text','text':'Proposed answer:\n'+json.dumps(answer,ensure_ascii=False)}]
    messages=[{'role':'system','content':(ROOT/'prompts/multisurvey_review.txt').read_text()},
              {'role':'user','content':blocks}]
    def validator(obj):
        assert type(obj.get('usable')) is bool and isinstance(obj.get('major_errors'),list) and isinstance(obj.get('minor_notes'),list)
        assert obj['usable']==(len(obj['major_errors'])==0),'Reviewer decision/error-list inconsistent'
    return f'review:{tag}:{item["row"]["sample_id"]}',messages,validator


def attach(item,audit):
    row=copy.deepcopy(item['row'])
    answer=student_answer(audit['content'])
    if row['messages'][-1]['role']=='assistant':row['messages'].pop()
    row['messages'].append({'role':'assistant','content':json.dumps(answer,ensure_ascii=False)})
    row.setdefault('provenance',{}).update(teacher_model='gpt-5.6-terra',teacher_provider=audit['provider'],
        teacher_request_sha256=audit['request_sha256'],teacher_job_id=audit['job_id'],manual_answer_edits=0,
        teacher_self_review_available='quality' in audit['content'],
        extraction='Student JSON extraction only; original response retained')
    return row


def student_answer(obj):
    return obj['answer'] if set(obj)=={'answer','quality'} else obj


def run():
    lock=(GEN/'qa/.lock');lock.parent.mkdir(parents=True,exist_ok=True);handle=lock.open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    teacher=Teacher();new=make_new_rows();existing=existing_items();allitems=existing+new
    write(GEN/'qa/teacher_protocol.json',{'config_sha256':sha(ROOT/'configs/multisurvey_v1.json'),
          'teacher_prompt_sha256':sha(ROOT/'prompts/multisurvey_teacher.txt'),'review_prompt_sha256':sha(ROOT/'prompts/multisurvey_review.txt'),
          'providers':teacher.providers,'manual_answer_edits':0,'test_objects_sent_to_teacher':0,
          'implementation_sha256':{p:sha(ROOT/p) for p in ['scripts/multisurvey/qa.py','scripts/multisurvey/catalog.py',
               'scripts/multisurvey/acquisition.py','code/spectral_llm/spectral_llm/data/native_rendering.py']},
          'payload':{'reasoning_effort':'high','max_completion_tokens':9000}})
    explain=[r for r in new if r['row']['answer_style']=='explanation'];pilot=[]
    for cls in CLASSES:
        for mode in ('spectrum','joint','catalog_only'):
            part=[r for r in explain if r['targets']['class']==cls and r['row']['input_modality']==mode]
            pilot+=part[:CFG['pilot_per_class_modality']]
    assert len(pilot)==36
    jobs=[generation_job(r) for r in pilot];generated=teacher.batch(jobs,'qa_pilot_generation');pilot_items=[];reviews=[]
    for item,job in zip(pilot,jobs):
        audit=generated[job[0]]
        if isinstance(audit,dict):
            pilot_items.append(attach(item,audit));reviews.append(review_job(item,student_answer(audit['content']),'pilot'))
    checked=teacher.batch(reviews,'qa_pilot_review')
    passed=sum(isinstance(a,dict) and a['content']['usable'] for a in checked.values())
    pilot_rejected={item['row']['sample_id'] for item in pilot
                    if ('review:pilot:'+item['row']['sample_id']) in checked and
                    (not isinstance(checked['review:pilot:'+item['row']['sample_id']],dict)
                     or not checked['review:pilot:'+item['row']['sample_id']]['content']['usable'])}
    write(GEN/'qa/pilot.json',{'rows':pilot_items,'accepted':len(pilot_items),'review_passed':passed,'requested':36,
          'review_rejected_not_exported':sorted(pilot_rejected)})
    assert passed>=33,'Pilot substantive quality below 90%; inspect raw output and improve prompt before bulk generation'
    controls=[]
    for mode in ('spectrum','catalog_only'):
        item=next(i for i in pilot if i['row']['input_modality']==mode and i['targets']['class']=='QSO')
        fake={**item['targets'],'evidence':[],
              'reason':'A strong C IV emission line is visibly measured at 75000 Angstrom in the supplied observations, conclusively establishing the classification.'}
        controls.append(review_job(item,fake,'synthetic_negative_'+mode))
    control_results=teacher.batch(controls,'qa_reviewer_negative_controls')
    write(GEN/'qa/negative_controls.json',{k:v['content'] if isinstance(v,dict) else v for k,v in control_results.items()})
    assert all(isinstance(r,dict) and not r['content']['usable'] for r in control_results.values()),'Independent reviewer missed a clear negative control'
    # Existing explanation answers are checked against the changed images before
    # reuse. The independent reviewer may reject, but may not rewrite an answer.
    static_flags=[]
    for i in existing:
        if i['row']['answer_style']=='explanation' and not i['requires_regeneration']:
            try:validate_answer(i['original_answer'],i)
            except (AssertionError,ValueError,TypeError) as exc:
                i['requires_regeneration']=True;static_flags.append({'sample_id':i['row']['sample_id'],'reason':str(exc)})
    write(GEN/'qa/existing_program_flags.json',static_flags)
    old_explain=[i for i in existing if i['row']['answer_style']=='explanation' and not i['requires_regeneration']]
    old_jobs=[review_job(i,strict_json(i['row']['messages'][-1]['content']),'existing_visibility') for i in old_explain]
    old_checks=teacher.batch(old_jobs,'qa_existing_visibility')
    regenerate=[];accepted=[];discard=[{'sample_id':sid,'origin':'new','reason':'Pilot independent review found a major error'} for sid in sorted(pilot_rejected)]
    for item in existing:
        if item['row']['answer_style']=='direct':accepted.append(item['row']);continue
        if item['requires_regeneration']:regenerate.append(item);continue
        check=old_checks['review:existing_visibility:'+item['row']['sample_id']]
        if isinstance(check,dict) and check['content']['usable']:
            try:validate_answer(strict_json(item['row']['messages'][-1]['content']),item)
            except (AssertionError,ValueError,TypeError):regenerate.append(item);continue
            accepted.append(item['row'])
        else:regenerate.append(item)
    generation_items=[i for i in explain if i['row']['sample_id'] not in pilot_rejected]+regenerate
    gen_jobs=[generation_job(i) for i in generation_items]
    batch=teacher.batch(gen_jobs,'qa_generation')
    for item,job in zip(generation_items,gen_jobs):
        audit=batch[job[0]]
        if isinstance(audit,dict):accepted.append(attach(item,audit))
        else:discard.append({'sample_id':item['row']['sample_id'],'origin':item['origin'],'reason':'teacher_failed_after_one_fallback'})
    accepted += [i['row'] for i in new if i['row']['answer_style']=='direct']
    # Fixed stratified audit: 90 old + 90 new, ten per class/modality. Extension
    # examples and high-z cases additionally enter the risk inspection document.
    byid={i['row']['sample_id']:i for i in allitems};rng=random.Random(CFG['seed']);audit_items=[]
    for origin in ('existing','new'):
        for cls in CLASSES:
            for mode in ('spectrum','joint','catalog_only'):
                group=[r for r in accepted if r['answer_style']=='explanation' and byid[r['sample_id']]['origin']==origin
                       and byid[r['sample_id']]['targets'].get('class')==cls and r['input_modality']==mode]
                rng.shuffle(group);audit_items+=group[:10]
    assert len(audit_items)==180,'Insufficient class/modality audit coverage'
    selected_ids={r['sample_id'] for r in audit_items}
    # Keep the 180 class/modality audit intact, then add high-risk extensions,
    # high-z and long-context cases instead of letting random sampling miss them.
    for predicate in [lambda r:r['task_type']=='bal',lambda r:r['task_type']=='changing_look_Hbeta',
                      lambda r:(byid[r['sample_id']]['targets'].get('redshift') or 0)>4,
                      lambda r:sum(len(m['content']) for m in r['messages'])>6000]:
        group=[r for r in accepted if r['answer_style']=='explanation' and r['sample_id'] not in selected_ids and predicate(r)]
        rng.shuffle(group)
        for r in group[:5]:audit_items.append(r);selected_ids.add(r['sample_id'])
    audit_jobs=[review_job(byid[r['sample_id']],strict_json(r['messages'][-1]['content']),'final_v0') for r in audit_items]
    final_checks=teacher.batch(audit_jobs,'qa_final_audit');failures=defaultdict(list);flagged=set()
    for row,job in zip(audit_items,audit_jobs):
        check=final_checks[job[0]];item=byid[row['sample_id']]
        if not isinstance(check,dict) or not check['content']['usable']:
            group=(item['origin'],item['targets'].get('class'),row['input_modality'],row['task_type']);failures[group].append(row['sample_id']);flagged.add(row['sample_id'])
    # Each class/modality group has ten audited answers. One clear error exceeds
    # 5%; regenerate that group's explanation answers once, retaining all raw versions.
    revision_items=[byid[r['sample_id']] for r in accepted if r['answer_style']=='explanation' and
                    (byid[r['sample_id']]['origin'],byid[r['sample_id']]['targets'].get('class'),r['input_modality'],r['task_type']) in failures]
    if revision_items:
        revision_jobs=[generation_job(i,revision=1) for i in revision_items]
        revisions=teacher.batch(revision_jobs,'qa_correcting_flagged_strata');replace={}
        for item,job in zip(revision_items,revision_jobs):
            value=revisions[job[0]];sid=item['row']['sample_id']
            if isinstance(value,dict):replace[sid]=attach(item,value)
            else:discard.append({'sample_id':sid,'reason':'one_correction_round_failed'})
        accepted=[replace.get(r['sample_id'],r) for r in accepted if r['sample_id'] not in {i['row']['sample_id'] for i in revision_items} or r['sample_id'] in replace]
        # Re-review the same fixed flagged-stratum audit cases and remove any
        # repeated clear failure. Do not initiate an unbounded generation loop.
        accepted_map={r['sample_id']:r for r in accepted}
        recheck_rows=[accepted_map[r['sample_id']] for r in audit_items if r['sample_id'] in replace]
        rechecks=teacher.batch([review_job(byid[r['sample_id']],strict_json(r['messages'][-1]['content']),'final_v1') for r in recheck_rows],
                              'qa_correction_review')
        bad={r['sample_id'] for r in recheck_rows if not isinstance(rechecks['review:final_v1:'+r['sample_id']],dict)
             or not rechecks['review:final_v1:'+r['sample_id']]['content']['usable']}
        accepted=[r for r in accepted if r['sample_id'] not in bad]
        discard += [{'sample_id':s,'reason':'repeated_major_error_after_correction'} for s in bad]
    write(GEN/'qa/accepted_rows.json',accepted);write(GEN/'qa/discarded.json',discard)
    write(GEN/'qa/quality_report.json',{'complete':True,'pilot_requested':36,'pilot_review_passed':passed,
          'reviewer_negative_controls_rejected':2,
          'existing_explanations_checked':len(old_explain),'existing_regenerated':len(regenerate),
          'final_stratified_audit_n':180,'additional_risk_audit_n':len(audit_items)-180,
          'final_audit_n':len(audit_items),'first_audit_major_errors':len(flagged),
          'corrected_strata':[list(k) for k in failures],'correction_rows':len(revision_items),
          'accepted_rows':len(accepted),'discarded_rows':len(discard),'manual_answer_edits':0,
          'review_limit':'Model review and program checks do not certify every scientific statement.'})
