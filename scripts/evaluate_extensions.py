#!/usr/bin/env python3
"""Paired checkpoint evaluation on frozen BAL and two-epoch H-beta inputs."""
import argparse
import copy
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code/spectral_llm')]
from project_utils import read,write,sha


def jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def inference_rows(rows,cfg):
    if cfg.get('conditions'):rows=[r for r in rows if r['condition'] in cfg['conditions']]
    if cfg.get('extension_output_mode','direct')=='direct':return rows
    assert cfg['extension_output_mode']=='training_format'
    result=copy.deepcopy(rows)
    for row in result:
        row['messages'][0]['content']=cfg['training_system_prompt']
        row['messages'][-1]['content']+=' Explain the spectral evidence for your assessment.'
        if row['condition']=='bal_multiturn':row['first_messages'][0]['content']=cfg['training_system_prompt']
    return result


def worker(cfg,out,checkpoint,rank,world,batch_size=32):
    import torch
    from spectral_llm.training.vl_baseline import load_vl,make_processor,VLDataCollator
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);torch.cuda.set_device(0)
    data=ROOT/cfg['data'];rows=inference_rows(read(data/'extension_test_inputs.json')[rank::world],cfg)
    hashes=read(data/'image_hashes.json')
    model=load_vl(cfg,adapter=checkpoint).cuda().eval();model.config.use_cache=True
    processor=make_processor(cfg['model'],enable_thinking=False);processor.tokenizer.padding_side='left'
    collator=VLDataCollator(processor,3072,inference=True)
    def generate(work,path,max_tokens):
        saved=jsonl(path);done={r['sample_id'] for r in saved};pending=[r for r in work if r['sample_id'] not in done]
        # Keep two-image batches separate from single-image batches for memory efficiency.
        pending.sort(key=lambda r:(len(r['images']),r['sample_id']))
        i=0;bs=batch_size
        with path.open('a',buffering=1) as stream:
            while i<len(pending):
                nimages=len(pending[i]['images']);cap=bs if nimages==1 else min(bs,max(1,batch_size//2))
                batch=[]
                for r in pending[i:i+cap]:
                    if len(r['images'])!=nimages:break
                    batch.append(r)
                for r in batch:
                    for p in r['images']:assert sha(ROOT/p)==hashes[p]
                encoded=collator(batch).to('cuda')
                try:
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                        result=model.generate(**encoded,max_new_tokens=max_tokens,do_sample=False,use_cache=True,logits_to_keep=1,
                            eos_token_id=processor.tokenizer.eos_token_id,pad_token_id=processor.tokenizer.pad_token_id)
                except torch.OutOfMemoryError:
                    del encoded;torch.cuda.empty_cache()
                    if bs==1:raise
                    bs=max(1,bs//2);continue
                for r,tokens in zip(batch,result[:,encoded['input_ids'].shape[1]:]):
                    a={'sample_id':r['sample_id'],'target_id':r['target_id'],'condition':r['condition'],
                       'generated':processor.tokenizer.decode(tokens,skip_special_tokens=True),
                       'truncated':bool(len(tokens)==max_tokens and not (tokens==processor.tokenizer.eos_token_id).any()),
                       'messages':r['messages'],'images':r['images']}
                    stream.write(json.dumps(a)+'\n')
                i+=len(batch)
                write(out/f'worker{rank}.json',{'stage':path.name,'completed':i+len(done),'total':len(work),'batch_size':bs,'updated':time.time()})
                del encoded,result
        return {r['sample_id']:r for r in jsonl(path)}
    firstrows=[{**r,'messages':r['first_messages']} for r in rows if r['condition']=='bal_multiturn']
    first=generate(firstrows,out/f'first.rank{rank}.jsonl',64)
    final=[]
    for r in rows:
        if r['condition']=='bal_multiturn':
            # Generated first response is retained verbatim; the image appears once.
            question=r['messages'][-1]
            history=r['first_messages']+[{'role':'assistant','content':first[r['sample_id']]['generated']},question]
            history[0]={'role':'system','content':cfg['training_system_prompt'] if cfg.get('extension_output_mode')=='training_format' else 'For the current BAL question, return only valid JSON with "bal": true, false, or null if uncertain. Use the preceding conversation and original spectrum. Do not output evidence or reason.'}
            final.append({**r,'messages':history})
        else:final.append(r)
    generate(final,out/f'predictions.rank{rank}.jsonl',cfg.get('max_new_tokens',64))
    write(out/f'worker{rank}.json',{'state':'completed','total':len(rows)})


def score(cfg,out):
    labels={r['sample_id']:r for r in read(ROOT/cfg['data']/'extension_test_labels.json')
            if not cfg.get('conditions') or r['condition'] in cfg['conditions']}
    rows=[r for p in sorted(out.glob('predictions.rank*.jsonl')) for r in jsonl(p)]
    assert len(rows)==len(labels)==len({r['sample_id'] for r in rows})
    groups={};decisions=[]
    for r in rows:
        ref=labels[r['sample_id']];task='bal' if r['condition'].startswith('bal') else 'changing_look'
        try:p=json.loads(r['generated'])
        except ValueError:p={}
        if not isinstance(p,dict):p={}
        v=p.get(task);valid=type(v) is bool and not r['truncated']
        pred=str(v) if valid else 'INVALID'
        transition=p.get('transition') if valid else None
        schema_ok=valid
        if cfg.get('extension_output_mode')=='training_format':
            schema_ok=valid and isinstance(p.get('evidence'),list) and isinstance(p.get('reason'),str)
            if task=='changing_look':schema_ok=schema_ok and transition in ['turn_on','turn_off','no_change','uncertain']
        d={**r,'prediction':pred,'reference':str(ref[task]),'transition_prediction':transition,'transition_reference':ref.get('transition'),
           'requested_schema_valid':bool(schema_ok)}
        decisions.append(d);groups.setdefault(r['condition'],[]).append(d)
    metrics={}
    for condition,group in groups.items():
        n=len(group);positive=sum(r['reference']=='True' for r in group);negative=n-positive
        tp=sum(r['prediction']==r['reference']=='True' for r in group)
        tn=sum(r['prediction']==r['reference']=='False' for r in group)
        fp=sum(r['prediction']=='True' and r['reference']=='False' for r in group)
        fn=positive-tp
        m={'n':n,'accuracy':(tp+tn)/n,'positive_recall':tp/positive if positive else None,
           'negative_recall':tn/negative if negative else None,'precision':tp/(tp+fp) if tp+fp else 0,
           'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'invalid':sum(r['prediction']=='INVALID' for r in group),
           'truncated':sum(r['truncated'] for r in group),'requested_schema_valid':sum(r['requested_schema_valid'] for r in group),'confusion_rows':['True','False'],
           'confusion_columns':['True','False','INVALID'],
           'confusion':[[sum(r['reference']==t and r['prediction']==v for r in group) for v in ['True','False','INVALID']] for t in ['True','False']]}
        if condition.startswith('cl'):
            m['transition_accuracy']=sum(r['transition_prediction']==r['transition_reference'] for r in group)/n
            m['joint_decision_direction_accuracy']=sum(r['prediction']==r['reference'] and r['transition_prediction']==r['transition_reference'] for r in group)/n
        metrics[condition]=m
    paired={c:{r['target_id']:r for r in group} for c,group in groups.items()}
    if {'cl_forward','cl_reverse'}<=set(paired):
        metrics['cl_order_pair']={'n':len(paired['cl_forward'])}
        metrics['cl_order_pair']['both_directions_correct']=sum(all(paired[c][tid]['prediction']==paired[c][tid]['reference'] and paired[c][tid]['transition_prediction']==paired[c][tid]['transition_reference'] for c in ['cl_forward','cl_reverse']) for tid in paired['cl_forward'])
    first={r['sample_id']:r for p in out.glob('first.rank*.jsonl') for r in jsonl(p)}
    for r in groups.get('bal_multiturn',[]):
        assert r['messages'][2]['content']==first[r['sample_id']]['generated']
    write(out/'decisions.json',decisions);write(out/'metrics.json',metrics)
    write(out/'verification.json',{'passed':True,'predictions':len(rows),'actual_first_turn_histories':len(first),
        'no_teacher_answers_used_at_inference':True,'metrics_sha256':sha(out/'metrics.json')})
    (out/'COMPLETED').write_text('completed\n')
    print(json.dumps(metrics),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/eval_paper/extensions_explanation.json');p.add_argument('--checkpoint');p.add_argument('--output')
    p.add_argument('--gpus');p.add_argument('--worker',type=int,default=-1);p.add_argument('--score',action='store_true')
    p.add_argument('--batch-size',type=int)
    args=p.parse_args();cfg=read(ROOT/args.config)
    args.gpus = args.gpus or cfg['gpus']
    args.batch_size = args.batch_size or cfg['evaluation_batch_size']
    args.checkpoint=args.checkpoint or cfg['checkpoint'];args.output=args.output or cfg['output']
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True);checkpoint=ROOT/args.checkpoint;gpus=args.gpus.split(',')
    if args.score:return score(cfg,out)
    if args.worker>=0:return worker(cfg,out,checkpoint,args.worker,len(gpus),args.batch_size)
    data=ROOT/cfg['data'];report=read(data/'report.json')
    if cfg.get('render_policy'):assert report.get('render_policy')==cfg['render_policy']
    for name,digest in report['file_sha256'].items():assert sha(data/name)==digest
    protocol={'checkpoint':args.checkpoint,'checkpoint_sha256':{p.name:sha(p) for p in checkpoint.glob('*') if p.is_file()},
              'data_report_sha256':sha(ROOT/cfg['data']/'report.json'),'script_sha256':sha(__file__),
              'module_sha256':sha(ROOT/'code/spectral_llm/spectral_llm/training/vl_baseline.py'),
              'generation':{'max_new_tokens':cfg.get('max_new_tokens',64),'first_turn_max_new_tokens':64,'do_sample':False,'enable_thinking':False},
              'initial_batch_size':args.batch_size,'gpus':args.gpus,'output_mode':cfg.get('extension_output_mode','direct'),
              'configuration_sha256':sha(ROOT/args.config)}
    if (out/'protocol.json').exists():assert read(out/'protocol.json')==protocol
    else:write(out/'protocol.json',protocol)
    if (out/'COMPLETED').exists():return
    children=[]
    try:
        write(out/'status.json',{'state':'running','pid':os.getpid()})
        for rank,gpu in enumerate(gpus):
            with (out/f'worker{rank}.log').open('ab',buffering=0) as log:
                children.append(subprocess.Popen([sys.executable,__file__,'--config',args.config,'--checkpoint',args.checkpoint,'--output',args.output,'--gpus',args.gpus,'--batch-size',str(args.batch_size),'--worker',str(rank)],cwd=ROOT,
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false'},stdout=log,stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None,0) for p in children):raise RuntimeError('Extension inference worker failed')
            time.sleep(5)
        assert all(p.returncode==0 for p in children)
        score(cfg,out);write(out/'status.json',{'state':'completed'})
    except BaseException as e:
        for p in children:
            if p.poll() is None:p.terminate()
        write(out/'status.json',{'state':'failed','error':str(e)});raise


if __name__=='__main__':main()
