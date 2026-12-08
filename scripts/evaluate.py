#!/usr/bin/env python3
"""Frozen joint JSON evaluation with original model outputs and blind GPU workers."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code/spectral_llm')]
from project_utils import read,write,sha

def inputs(cfg,limit):
    rows=read(ROOT/cfg['data']/'test_joint.json')
    if limit:rows=[rows[i*len(rows)//limit] for i in range(limit)]
    assert all(set(r)=={'sample_id','target_id','task_type','image','messages'} for r in rows)
    assert all([m['role'] for m in r['messages']]==['system','user'] for r in rows)
    assert all(r['image'] or cfg.get('input_modality')=='catalog_only' for r in rows)
    return rows


def worker(args,cfg,out):
    import torch
    from spectral_llm.training.vl_baseline import load_vl,make_processor,VLDataCollator
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);torch.cuda.set_device(0)
    rows=inputs(cfg,args.limit)[args.rank::cfg['world_size']]
    path=out/f'predictions.rank{args.rank}.jsonl'
    saved=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    done={r['sample_id'] for r in saved};assert len(done)==len(saved)
    assert done<={r['sample_id'] for r in rows}
    pending=[r for r in rows if r['sample_id'] not in done]
    if not pending:return
    model=load_vl(cfg,adapter=ROOT/cfg['checkpoint']).cuda().eval();model.config.use_cache=True
    processor=make_processor(cfg['model'],enable_thinking=False);processor.tokenizer.padding_side='left'
    collator=VLDataCollator(processor,cfg['max_sequence_length'],inference=True)
    image_hashes={r['target_id']:r['sha256'] for r in read(ROOT/cfg['data']/'image_manifest.json')}
    batch_size=cfg['evaluation_batch_size'];i=0;start=time.monotonic()
    with path.open('a',buffering=1) as stream:
        while i<len(pending):
            batch=pending[i:i+batch_size]
            for r in batch:
                if r['image']:assert sha(ROOT/r['image'])==image_hashes[r['target_id']]
            encoded=collator(batch).to('cuda')
            try:
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    output=model.generate(**encoded,max_new_tokens=cfg['max_new_tokens'],do_sample=False,
                           use_cache=True,logits_to_keep=1,eos_token_id=processor.tokenizer.eos_token_id,
                           pad_token_id=processor.tokenizer.pad_token_id)
            except torch.OutOfMemoryError:
                if batch_size==1:raise
                del encoded;torch.cuda.empty_cache();batch_size=max(1,batch_size//2);continue
            tails=output[:,encoded['input_ids'].shape[1]:]
            for r,tokens in zip(batch,tails):
                stream.write(json.dumps({'sample_id':r['sample_id'],'target_id':r['target_id'],'task_type':'joint',
                    'generated':processor.tokenizer.decode(tokens,skip_special_tokens=True),
                    'token_limit_reached':bool(len(tokens)==cfg['max_new_tokens'] and not (tokens==processor.tokenizer.eos_token_id).any())})+'\n')
            i+=len(batch)
            write(out/f'worker{args.rank}.json',{'state':'running','completed':len(done)+i,'total':len(rows),
                  'batch_size':batch_size,'seconds':time.monotonic()-start,'updated_at':time.time()})
            del encoded,output,tails
    write(out/f'worker{args.rank}.json',{'state':'completed','completed':len(rows),'total':len(rows),
          'batch_size':batch_size,'seconds':time.monotonic()-start})


def run(args,cfg):
    out=ROOT/cfg['output'];out=out/'smoke' if args.limit else out
    out.mkdir(parents=True,exist_ok=True)
    if args.worker:return worker(args,cfg,out)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    checkpoint=ROOT/cfg['checkpoint']
    assert (checkpoint/'checkpoint_meta.json').is_file() and (checkpoint/'adapter_model.safetensors').is_file()
    data=ROOT/cfg['data'];report=read(data/'report.json')
    if cfg.get('render_policy'):
        assert report.get('render_policy')==cfg['render_policy'],'Evaluation rendering policy differs from config'
    for p,h in report['file_sha256'].items():assert sha(data/p)==h
    paths=[Path(__file__),ROOT/args.config,ROOT/'code/spectral_llm/spectral_llm/evaluation/answers.py',
           ROOT/'scripts/score.py',ROOT/'code/spectral_llm/spectral_llm/training/vl_baseline.py',
           ROOT/'code/spectral_llm/spectral_llm/evaluation/metrics.py']
    protocol={'model_name':cfg['model_name'],'config':cfg,'limit':args.limit,'data_directory':str(data),
        'checkpoint':str(checkpoint),'checkpoint_metadata':read(checkpoint/'checkpoint_meta.json'),
        'checkpoint_sha256':{str(p.relative_to(checkpoint)):sha(p) for p in checkpoint.rglob('*') if p.is_file()},
        'file_sha256':report['file_sha256'],'implementation_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths},
        'generation':{'max_new_tokens':cfg['max_new_tokens'],'do_sample':False,'enable_thinking':False},
        'scope':cfg.get('scope',('One direct class/redshift JSON answer per frozen object; no explanation requested. Identical checkpoint, images and reference labels; no catalog labels in inference.'
                 if cfg.get('direct_prediction') else 'One joint classification/redshift/evidence answer per frozen object. No catalog labels in inference. Strict full-JSON parsing; no target recovery from explanation.'))}
    if (out/'protocol.json').exists():assert read(out/'protocol.json')==protocol
    else:
        write(out/'protocol.json',protocol)
        for p in paths:
            dest=out/'implementation'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    if (out/'COMPLETED').exists():return
    children=[];start=time.monotonic()
    write(out/'status.json',{'state':'running','stage':'inference','pid':os.getpid(),'total':len(inputs(cfg,args.limit))})
    try:
        for rank,gpu in enumerate(cfg['gpus'].split(',')):
            env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false',
                 'PYTHONUNBUFFERED':'1'}
            with (out/f'worker{rank}.log').open('ab',buffering=0) as log:
                children.append(subprocess.Popen([sys.executable,'-u',__file__,'--config',args.config,
                     '--worker','--rank',str(rank),'--limit',str(args.limit),'--gpus',cfg['gpus']],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None,0) for p in children):raise RuntimeError('Inference worker failed')
            states=[read(p) for p in out.glob('worker*.json')]
            write(out/'progress.json',{'completed':sum(s['completed'] for s in states),
                  'total':len(inputs(cfg,args.limit)),'seconds':time.monotonic()-start,'workers':states,'updated_at':time.time()})
            time.sleep(5)
        assert all(p.returncode==0 for p in children)
        rows=[json.loads(s) for rank in range(cfg['world_size']) for s in (out/f'predictions.rank{rank}.jsonl').read_text().splitlines()]
        expected={r['sample_id'] for r in inputs(cfg,args.limit)}
        assert len(rows)==len(expected) and {r['sample_id'] for r in rows}==expected
        (out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(rows,key=lambda r:r['target_id'])))
        write(out/'status.json',{'state':'completed','stage':'inference','total':len(rows),'seconds':time.monotonic()-start})
        subprocess.run([cfg.get('analysis_python', sys.executable),'scripts/score.py','--evaluation',str(out)],cwd=ROOT,check=True)
        (out/'COMPLETED').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+'\n')
    except BaseException as exc:
        for p in children:
            if p.poll() is None:p.terminate()
        for p in children:
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill()
        write(out/'status.json',{'state':'failed','error':str(exc)});raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    p.add_argument('--gpus', help='Comma-separated CUDA device indices')
    p.add_argument('--limit',type=int,default=0);p.add_argument('--worker',action='store_true');p.add_argument('--rank',type=int,default=0)
    args=p.parse_args();cfg=read(ROOT/args.config)
    if args.gpus:
        cfg.update(gpus=args.gpus, world_size=len(args.gpus.split(',')))
    run(args,cfg)
