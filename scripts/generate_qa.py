#!/usr/bin/env python3
"""Replay retained, controlled teacher requests; never edit an accepted answer.

Preparing requests is local. Only the explicit `run` subcommand calls an API.
New objects can use the same request-manifest schema and retained prompts.
"""
import argparse,base64,copy,fcntl,json,os,shlex,threading,time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from project_utils import ROOT,read,write,sha

def prepare(args):
 mapping=read(ROOT/'data/provenance/image_paths.json');jobs=[]
 for row in read(ROOT/args.qa_export):
  prov=row.get('provenance',{});source=prov.get('raw_attempt')
  if not source and prov.get('original_attempts'):source=prov['original_attempts'][-1]['path']
  if not source:continue  # Deterministic direct labels do not require a teacher.
  archived=ROOT/'data/provenance/raw_answers'/source
  if not archived.exists():continue
  attempt=read(archived)
  request=attempt.get('request',{})
  if 'messages' not in request:continue
  images=row.get('images') or [row['image']]
  images=[mapping[p]['new'] for p in images]
  expected=json.loads(row['messages'][-1]['content'])
  jobs.append({'sample_id':row['sample_id'],'target_id':row['target_id'],'images':images,
    'student_messages':row['messages'][:-1],'request':request,
    'expected_targets':{k:expected[k] for k in ['class','redshift','bal','changing_look','transition'] if k in expected},
    'required_fields':sorted(expected),'provenance':{'source_attempt':str(archived.relative_to(ROOT)),'source_sha256':sha(archived)}})
  if args.limit and len(jobs)>=args.limit:break
 assert jobs,'No retained teacher requests found in this export'
 write(ROOT/args.requests,jobs);print(f'Prepared {len(jobs)} requests; no API calls.')

def key(cfg):
 name=cfg['credential_variable']
 if os.environ.get(name):return os.environ[name]
 credential_file=cfg.get('credential_file')
 lines=Path(credential_file).expanduser().read_text().splitlines() if credential_file else []
 for line in lines:
  line=line.strip().removeprefix('export ')
  if line.startswith(name+'='):
   values=shlex.split(line.split('=',1)[1],comments=True)
   if values:return values[0]
 raise RuntimeError(f'Missing credential variable {name}')

class Limiter:
 def __init__(self,rpm):self.rpm=rpm;self.starts=deque();self.lock=threading.Lock()
 def wait(self):
  while True:
   with self.lock:
    now=time.monotonic()
    while self.starts and now-self.starts[0]>=60:self.starts.popleft()
    if len(self.starts)<self.rpm:self.starts.append(now);return
    delay=max(.05,60-(now-self.starts[0]))
   time.sleep(min(delay,1.))

def run(args):
 import requests
 cfg=read(ROOT/args.config);secret=key(cfg);jobs=read(ROOT/args.requests);out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
 lock=(out/".lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if args.limit:jobs=jobs[:args.limit]
 assert len({r['sample_id'] for r in jobs})==len(jobs)
 limiter=Limiter(cfg['requests_per_minute'])
 def one(job):
  import hashlib
  case=out/'cases'/hashlib.sha256(job['sample_id'].encode()).hexdigest()[:20]
  if (case/'accepted.json').exists():return read(case/'accepted.json')
  payload=copy.deepcopy(job['request']);payload['model']=cfg['model'];payload['stream']=False
  payload['max_completion_tokens']=cfg['max_completion_tokens']
  image_index=0
  for message in payload['messages']:
   if not isinstance(message['content'],list):continue
   for block in message['content']:
    if block.get('type')!='image_url':continue
    spec=block['image_url'];h=spec.get('sha256')
    path=ROOT/f'data/images/{h[:2]}/{h}.png' if h else ROOT/job['images'][image_index]
    if not path.exists():path=ROOT/job['images'][image_index]
    if h:assert sha(path)==h
    block['image_url']={'url':'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()}
    image_index+=1
  assert image_index==len(job['images'])
  write(case/'input.json',job)
  for attempt in range(1,cfg['max_attempts']+1):
   limiter.wait()
   audit={"accepted":False,"attempt":attempt,"started":time.time()}
   try:
    response=requests.post(cfg['endpoint'],headers={'Authorization':'Bearer '+secret},json=payload,timeout=cfg['timeout_seconds'])
    audit.update(status_code=response.status_code,response_text=response.text)
    write(case/f'attempt{attempt}.json',audit)
    response.raise_for_status();body=response.json();audit['response']=body;raw=body['choices'][0]['message']['content'];parsed=json.loads(raw)
    assert isinstance(parsed,dict) and set(parsed)==set(job['required_fields']),'Output schema mismatch'
    for field,value in job['expected_targets'].items():
     actual=parsed.get(field)
     if field=='redshift' and value is not None:assert type(actual) in (int,float) and abs(actual-value)<1e-8
     else:assert type(actual)==type(value) and actual==value,(field,'reference mismatch')
    audit.update(accepted=True);write(case/f'attempt{attempt}.json',audit)
    row={k:job[k] for k in ['sample_id','target_id','images']}
    row.update(messages=job['student_messages']+[{'role':'assistant','content':raw}],provenance={'source_request':job['provenance'],'response_file':str((case/f'attempt{attempt}.json').relative_to(ROOT)),'manual_answer_edits':0,'validation':'schema and reference only; explanations not independently certified'})
    write(case/'accepted.json',row);return row
   except Exception as exc:
    error=str(exc).replace(secret,'[REDACTED]')
    audit.update(error=error);write(case/f'attempt{attempt}.json',audit)
  return None
 with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:rows=list(pool.map(one,jobs))
 accepted=[r for r in rows if r is not None]
 write(out/'train.json',accepted);write(out/'report.json',{'requested':len(jobs),'accepted':len(accepted),'failed':len(jobs)-len(accepted),'manual_answer_edits':0,'failed_policy':'discard after one retry; no answer fallback'})
 print(f'Accepted {len(accepted)}/{len(jobs)}; original outputs preserved.')

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);p.add_argument('--config',default='configs/generate_qa.json')
 p.add_argument('--qa-export',default='data/provenance/qa_exports/core_train.json');p.add_argument('--requests',default='data/generation/requests.json')
 p.add_argument('--output',default='data/generation/new_batch');p.add_argument('--limit',type=int,default=5);args=p.parse_args()
 prepare(args) if args.stage=='prepare' else run(args)
if __name__=='__main__':main()
