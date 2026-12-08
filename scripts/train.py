#!/usr/bin/env python3
"""Train the spectrum VLM with assistant-only loss and separate vision/merger/LoRA learning rates."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import torch
from transformers import Trainer,TrainingArguments,TrainerCallback,set_seed
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code/spectral_llm')]
from spectral_llm.training.vl_baseline import load_vl,make_processor,VLDataCollator,vl_optimizer_groups
from project_utils import read,write,sha
from spectral_llm.training.efficient_sft import CoordinatedSampler,CoreThenExtensionsSampler,supervised_positions,example_mean_cross_entropy,chunked_example_cross_entropy


class VLTrainer(Trainer):
    def __init__(self,*args,vl_cfg=None,**kwargs):
        self.vl_cfg=vl_cfg or {}
        super().__init__(*args,**kwargs)

    def _build_accelerator_args(self,**kwargs):
        result=super()._build_accelerator_args(**kwargs)
        if self.vl_cfg.get('gradient_as_bucket_view'):
            for handler in result.get('kwargs_handlers',[]):
                if hasattr(handler,'gradient_as_bucket_view'):handler.gradient_as_bucket_view=True
        return result

    def _get_train_sampler(self, train_dataset=None):
        if getattr(self, 'preflight_sequential', False):
            from torch.utils.data import SequentialSampler
            return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)
        if self.vl_cfg.get('coordinated_sampling'):
            rows=train_dataset if train_dataset is not None else self.train_dataset
            lengths=read(ROOT/self.vl_cfg['data']/'token_lengths.json')
            if self.vl_cfg.get('training_curriculum')=='core_then_extensions':
                return CoreThenExtensionsSampler([lengths[r['sample_id']] for r in rows],
                    [len(r.get('images') or ([r['image']] if r.get('image') else [])) for r in rows],
                    [r['task_type'] in ('bal','changing_look_Hbeta') for r in rows],
                    self.vl_cfg['world_size'],self.vl_cfg['batch_per_gpu'],self.vl_cfg['gradient_accumulation'],
                    self.vl_cfg['seed'],balanced=self.vl_cfg['coordinated_sampling']=='balanced')
            return CoordinatedSampler([lengths[r['sample_id']] for r in rows],
                [len(r.get('images') or ([r['image']] if r.get('image') else [])) for r in rows],
                self.vl_cfg['world_size'],self.vl_cfg['batch_per_gpu'],self.vl_cfg['gradient_accumulation'],
                self.vl_cfg['seed'],balanced=self.vl_cfg['coordinated_sampling']=='balanced')
        return super()._get_train_sampler(train_dataset)

    def _load_from_checkpoint(self,resume_from_checkpoint,model=None):
        if self.vl_cfg.get('allow_weights_only_resume'):
            from safetensors.torch import load_file
            from peft import set_peft_model_state_dict
            weights=load_file(str(Path(resume_from_checkpoint)/'adapter_model.safetensors'),device='cpu')
            result=set_peft_model_state_dict(model or self.model,weights,adapter_name='default')
            assert not result.unexpected_keys,result.unexpected_keys
            return
        return super()._load_from_checkpoint(resume_from_checkpoint,model=model)

    def _load_optimizer_and_scheduler(self,checkpoint):
        if checkpoint and self.vl_cfg.get('allow_weights_only_resume') and not (Path(checkpoint)/'optimizer.pt').exists():
            # The old run saved model-only checkpoints. Restore the original
            # cosine phase, but explicitly record fresh Adam moments and RNG.
            step=read(Path(checkpoint)/'trainer_state.json')['global_step']
            scheduler=getattr(self.lr_scheduler,'scheduler',self.lr_scheduler)
            scheduler.step(step)
            if self.is_world_process_zero():write(Path(self.args.output_dir)/'recovery.json',{
                'checkpoint':checkpoint,'resumed_step':step,'optimizer_state_restored':False,
                'rng_state_restored':False,'scheduler_phase_restored':True,
                'initial_learning_rates':scheduler.get_last_lr(),
                'checkpoint_model_sha256':sha(Path(checkpoint)/'adapter_model.safetensors'),
                'note':'Weights and training position restored; fresh optimizer moments. Not an exact optimizer/RNG resume.'})
            return
        return super()._load_optimizer_and_scheduler(checkpoint)

    def _load_best_model(self):
        # PEFT's default adapter loader can stage every DDP rank on CUDA:0.
        # Read on CPU and copy into each rank's existing model instead.
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        weights=load_file(str(Path(self.state.best_model_checkpoint)/'adapter_model.safetensors'),device='cpu')
        result=set_peft_model_state_dict(self.model,weights,adapter_name='default')
        assert not result.unexpected_keys,result.unexpected_keys

    def create_optimizer(self):
        if self.optimizer is None:
            groups=vl_optimizer_groups(self.model,self.vl_cfg)
            self.optimizer=torch.optim.AdamW(groups,**({'fused':True} if self.vl_cfg.get('fused_adamw') else {}))
            if self.is_world_process_zero():write(Path(self.args.output_dir)/'optimizer_groups.json',[
                {'name':g['name'],'learning_rate':g['lr'],'parameters':sum(p.numel() for p in g['params'])} for g in groups])
        return self.optimizer
    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        if self.vl_cfg.get('initial_adapter') and not getattr(self,'_initial_cache_released',False):
            # DDP's initial parameter broadcast can leave large reserved buffers;
            # release them before cuBLAS creates its first forward workspace.
            torch.cuda.empty_cache();self._initial_cache_released=True
        if self.vl_cfg.get('supervised_logits_only'):
            inputs=dict(inputs);labels=inputs.pop('labels')
            inputs['use_cache']=False
            positions=supervised_positions(labels)
            outputs=model(**inputs,logits_to_keep=positions)
            targets=labels[:,positions+1]
            if self.vl_cfg.get('loss_chunk_size') and torch.is_grad_enabled():
                loss=chunked_example_cross_entropy(outputs.logits,targets,self.vl_cfg['loss_chunk_size'])
            else:loss=example_mean_cross_entropy(outputs.logits,targets)
            outputs.loss=loss
        else:
            outputs=model(**inputs);loss=outputs.loss
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        return (loss,outputs) if return_outputs else loss


class StatusCallback(TrainerCallback):
    def __init__(self,stop_after_steps=None):self.stop_after_steps=stop_after_steps
    def on_train_begin(self,args,state,control,**kwargs):
        self.started=time.time()
        if state.is_world_process_zero:
            write(Path(args.output_dir)/'status.json',{'state':'running','stage':'training','step':state.global_step,
                'total_steps':state.max_steps,'epoch':state.epoch,'started_at_unix':self.started})
    def on_step_end(self,args,state,control,**kwargs):
        if state.is_world_process_zero:
            path=Path(args.output_dir)/'status.json'
            status=read(path) if path.exists() else {}
            status.update(state='running',step=state.global_step,epoch=state.epoch,total_steps=state.max_steps,
                          elapsed_seconds=time.time()-self.started)
            write(path,status)
            with (Path(args.output_dir)/'step_timing.jsonl').open('a') as f:
                f.write(json.dumps({'step':state.global_step,'elapsed_seconds':time.time()-self.started})+'\n')
        if self.stop_after_steps and state.global_step>=self.stop_after_steps:
            control.should_training_stop=True
            control.should_evaluate=True
            control.should_save=True
    def on_log(self,args,state,control,logs=None,**kwargs):
        if state.is_world_process_zero and logs:
            for k in ['loss','eval_loss','grad_norm']:
                if k in logs:assert math.isfinite(logs[k]),(k,logs[k])
            out=Path(args.output_dir)
            with (out/'train_metrics.jsonl').open('a') as f:f.write(json.dumps({'step':state.global_step,'epoch':state.epoch,**logs})+'\n')
            status=read(out/'status.json') if (out/'status.json').exists() else {}
            status.update(state='running',stage='training',step=state.global_step,epoch=state.epoch,
                          total_steps=state.max_steps,latest=logs)
            write(out/'status.json',status)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/train_paper.json')
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    cfg=read(ROOT/args.config);rank=int(os.environ.get('RANK','0'));torch.set_num_threads(4);set_seed(cfg['seed'])
    # Fused Qwen3.5 norms initialize on the current CUDA device, before Trainer exists.
    if cfg.get('model_type')=='qwen3_5':torch.cuda.set_device(int(os.environ.get('LOCAL_RANK','0')))
    assert int(os.environ.get('WORLD_SIZE','1'))==cfg['world_size'],'Launch with the configured GPU count'
    data=ROOT/cfg['data'];out=ROOT/'results'/cfg['run'];out=out/'preflight' if args.smoke else out/'training'
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'train_summary.json').exists(),'Training already completed'
    report=read(data/'report.json')
    if cfg.get('render_policy'):
        assert report.get('render_policy')==cfg['render_policy'], 'Dataset rendering policy differs from training config'
    assert report.get('complete',True),'Dataset generation is incomplete; wait for the final report'
    for p,h in report['file_sha256'].items():assert sha(data/p)==h
    train=read(data/'train.json');val=read(data/'val.json')
    benchmark=cfg.get('benchmark_steps',0)>0 and not args.smoke
    if benchmark:
        assert not (out/'step_timing.jsonl').exists(),'Use a fresh run directory; benchmark timings must not be appended to an earlier trial'
    if benchmark:train=read(ROOT/cfg['benchmark_data'])
    if cfg.get('require_token_verification'):
        checked=read(data/'token_verification.json')
        assert checked['passed'] and checked['dataset_report_sha256']==sha(data/'report.json')
        assert checked['max_tokens']<=cfg['max_sequence_length']
        if cfg.get('pad_to_multiple_of'):
            padded=read(data/'padded_collator_verification.json')
            assert padded['passed'] and padded['padding_multiple']==cfg['pad_to_multiple_of']
            assert padded['dataset_report_sha256']==sha(data/'report.json')
    if args.smoke:
        # Long captions, every task and multi-turn/image cases exercise the loader.
        chosen=sorted(train,key=lambda x:sum(len(m['content']) for m in x['messages']),reverse=True)[:56]
        chosen += [next(r for r in train if r['task_type']==task) for task in sorted({r['task_type'] for r in train})]
        if any(r.get('mode')=='multiturn' for r in train):chosen.append(next(r for r in train if r.get('mode')=='multiturn'))
        if (data/'preflight_examples.json').exists():
            chosen=read(data/'preflight_examples.json')
            train=(chosen*math.ceil(6*cfg['world_size']/len(chosen)))[:6*cfg['world_size']]
            val=chosen
        else:
            train=chosen;val=chosen[:14]
    processor=make_processor(cfg['model'],enable_thinking=cfg.get('enable_thinking'))
    collator=VLDataCollator(processor,cfg['max_sequence_length'],pad_to_multiple_of=cfg.get('pad_to_multiple_of'))
    trainer_class=VLTrainer
    model=load_vl(cfg)
    interval=3 if args.smoke else cfg['eval_interval']
    training_args=TrainingArguments(output_dir=str(out),num_train_epochs=1 if args.smoke else cfg['epochs'],
        max_steps=3 if args.smoke else cfg.get('benchmark_steps',-1),per_device_train_batch_size=cfg['batch_per_gpu'],
        per_device_eval_batch_size=cfg.get('validation_batch_per_gpu',1),gradient_accumulation_steps=2 if args.smoke else cfg['gradient_accumulation'],
        learning_rate=cfg['llm_learning_rate'],weight_decay=cfg['weight_decay'],warmup_steps=1 if args.smoke else cfg['warmup_steps'],
        torch_empty_cache_steps=cfg.get('torch_empty_cache_steps'),
        lr_scheduler_type='cosine',bf16=True,tf32=True,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False},ddp_find_unused_parameters=cfg.get('ddp_find_unused_parameters',True),
        max_grad_norm=cfg['max_grad_norm'],dataloader_num_workers=2,dataloader_pin_memory=True,
        remove_unused_columns=False,label_names=['labels'],report_to=[],seed=cfg['seed'],data_seed=cfg['seed'],
        logging_steps=1 if (args.smoke or benchmark) else 5,logging_first_step=True,eval_strategy='no' if benchmark else 'steps',eval_steps=interval,
        save_strategy='no' if benchmark else 'steps',save_steps=interval,save_total_limit=cfg.get('save_total_limit',2),save_only_model=True if args.smoke else cfg.get('save_only_model',True),
        load_best_model_at_end=not benchmark,metric_for_best_model='eval_loss',greater_is_better=False,
        prediction_loss_only=True,disable_tqdm=True)
    trainer=trainer_class(model=model,args=training_args,train_dataset=train,eval_dataset=val,
                      data_collator=collator,processing_class=processor,callbacks=[StatusCallback(None if args.smoke else cfg.get("stop_after_steps"))],vl_cfg=cfg)
    trainer.vl_cfg=cfg;trainer.model_accepts_loss_kwargs=False
    trainer.preflight_sequential=args.smoke and (data/'preflight_examples.json').exists()
    if benchmark and cfg.get('supervised_logits_only'):
        # Check the actual Qwen forward, in addition to the loss/gradient unit test.
        trainer.model.eval()
        probe=next(r for r in train if r.get('input_modality')=='spectrum' and r.get('answer_style')=='direct')
        batch={k:v.to(trainer.args.device) for k,v in collator([probe]).items()}
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            reference=trainer.model(**batch).loss
            selected=trainer.compute_loss(trainer.model,batch)
        torch.testing.assert_close(reference,selected,rtol=.003,atol=.003)
        if rank==0:write(out/'loss_equivalence.json',{'passed':True,'reference':reference.item(),'selected':selected.item(),
            'sample_id':probe['sample_id'],'model_mode':'eval; BF16 autocast',
            'reference_attention':cfg.get('attention_implementation','sdpa'),
            'selected_attention':cfg.get('attention_implementation','sdpa'),
            'gradient_equivalence_test':'tests/test_efficient_sft.py'})
        del batch,reference,selected
        if cfg.get('benchmark_reference_attention'):
            # Also exercise padded pairs and the two-image path across backends.
            examples=read(data/'preflight_examples.json')
            catalog=next(r for r in examples if not (r.get('images') or r.get('image')))
            double=next(r for r in examples if len(r.get('images',[]))==2)
            checks=[]
            for name,rows in [('catalog_pair',[catalog,catalog]),('mixed_pair',[catalog,probe]),('two_image_pair',[double,probe])]:
                batch={k:v.to(trainer.args.device) for k,v in collator(rows).items()}
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    trainer.model.set_attn_implementation(cfg['benchmark_reference_attention'])
                    logits=trainer.model(**{k:v for k,v in batch.items() if k!='labels'}).logits
                    reference=example_mean_cross_entropy(logits[:,:-1],batch['labels'][:,1:])
                    reference_tokens=logits[:,:-1].argmax(-1)[batch['labels'][:,1:]!=-100]
                    del logits
                    trainer.model.set_attn_implementation(cfg['attention_implementation'])
                    selected,outputs=trainer.compute_loss(trainer.model,batch,return_outputs=True)
                    positions=supervised_positions(batch['labels'])
                    selected_tokens=outputs.logits.argmax(-1)[batch['labels'][:,positions+1]!=-100]
                    agreement=(reference_tokens==selected_tokens).float().mean().item()
                    del outputs,reference_tokens,selected_tokens
                # Cross-backend BF16 rounding is distinct from the exact loss
                # optimization checked above. Require bounded loss drift and
                # agreement over supervised token predictions in several modes.
                torch.testing.assert_close(reference,selected,rtol=.02,atol=.005)
                assert agreement>=.95,(name,agreement)
                checks.append({'condition':name,'reference':reference.item(),'selected':selected.item(),
                               'supervised_token_argmax_agreement':agreement,
                               'sample_ids':[r['sample_id'] for r in rows]})
                del batch,reference,selected
            if rank==0:write(out/'attention_equivalence.json',{'passed':True,'checks':checks,'rtol':.02,'atol':.005,
                'minimum_token_argmax_agreement':.95,'scope':'BF16 numerical compatibility, not bitwise equivalence or task accuracy'})
        trainer.model.train();torch.cuda.empty_cache()
    if benchmark:torch.cuda.reset_peak_memory_stats()
    start=time.time()
    if rank==0:
        write(out/'protocol.json',{'config':cfg,'smoke':args.smoke,'training_samples':len(train),'validation_samples':len(val),
            'dataset_report_sha256':sha(data/'report.json'),'configuration_sha256':sha(ROOT/args.config),
            'initial_adapter_sha256':({p.name:sha(p) for p in (ROOT/cfg['initial_adapter']).glob('*') if p.is_file()} if cfg.get('initial_adapter') else {}),
            'script_sha256':sha(__file__),'module_sha256':sha(ROOT/'code/spectral_llm/spectral_llm/training/vl_baseline.py'),
            'efficient_sft_sha256':sha(ROOT/'code/spectral_llm/spectral_llm/training/efficient_sft.py'),
            'runtime_versions':{'torch':torch.__version__,'transformers':sys.modules['transformers'].__version__,
                'flash_attn':getattr(sys.modules.get('flash_attn'),'__version__',None)},
            'loss':'assistant-only; per-example token mean; accumulation averages examples',
            'model_files_sha256':{p.name:sha(p) for p in (ROOT/cfg['model']).glob('*') if p.is_file()}})
    resume=str(ROOT/cfg['resume_from_checkpoint']) if cfg.get('resume_from_checkpoint') and not args.smoke else None
    try:result=trainer.train(resume_from_checkpoint=resume)
    except BaseException as exc:
        if rank==0:write(out/'status.json',{'state':'failed','step':trainer.state.global_step,
            'epoch':trainer.state.epoch,'error':str(exc)[:1200]})
        raise
    if benchmark:
        training_peak_gib=torch.cuda.max_memory_allocated()/2**30
        if cfg.get('benchmark_stress_probe'):
            # No optimizer updates: test backward with retained Adam state on
            # deliberately homogeneous worst-case batches, including four images.
            examples=read(data/'preflight_examples.json')
            lengths=read(data/'token_lengths.json')
            double=next(r for r in examples if len(r.get('images',[]))==2)
            longest=max(examples,key=lambda r:lengths[r['sample_id']])
            catalog=max((r for r in examples if not (r.get('images') or r.get('image'))),key=lambda r:lengths[r['sample_id']])
            checks=[]
            for name,row in [('longest',longest),('two_images_each',double),('catalog',catalog)]:
                trainer.optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                batch={k:v.to(trainer.args.device) for k,v in collator([row]*cfg['batch_per_gpu']).items()}
                with trainer.compute_loss_context_manager():
                    loss=trainer.compute_loss(trainer.model_wrapped,batch)
                trainer.accelerator.backward(loss)
                peak=torch.tensor([torch.cuda.max_memory_allocated()/2**30],device=trainer.args.device)
                torch.distributed.all_reduce(peak,op=torch.distributed.ReduceOp.MAX)
                checks.append({'condition':name,'sample_id':row['sample_id'],'tokens':lengths[row['sample_id']],
                               'loss':loss.detach().item(),'peak_allocated_gib_all_ranks':peak.item()})
                del batch,loss,peak
            trainer.optimizer.zero_grad(set_to_none=True)
            if rank==0:write(out/'training_stress_probe.json',{'passed':True,'batch_per_gpu':cfg['batch_per_gpu'],
                'optimizer_steps_taken':0,'checks':checks})
        peak=torch.tensor([training_peak_gib],device=trainer.args.device)
        torch.distributed.all_reduce(peak,op=torch.distributed.ReduceOp.MAX)
        if rank==0:
            timing=[json.loads(line) for line in (out/'step_timing.jsonl').read_text().splitlines()]
            warmup=cfg.get('benchmark_warmup_steps',5)
            measured=timing[-1]['elapsed_seconds']-timing[warmup-1]['elapsed_seconds']
            count=timing[-1]['step']-timing[warmup-1]['step']
            effective=cfg['world_size']*cfg['batch_per_gpu']*cfg['gradient_accumulation']
            write(out/'benchmark_summary.json',{'complete':True,'steps':trainer.state.global_step,'warmup_steps_excluded':warmup,
                'measured_steps':count,'seconds_per_step':measured/count,'samples_per_second':effective*count/measured,
                'effective_batch':effective,'peak_allocated_gib_all_ranks':peak.item(),'metrics':result.metrics})
            write(out/'status.json',{'state':'benchmark_complete','step':trainer.state.global_step})
        if cfg.get('benchmark_eval_probe'):
            # Retain allocated optimizer state while checking worst-condition validation rows.
            torch.cuda.reset_peak_memory_stats()
            evaluation=trainer.evaluate(eval_dataset=read(data/'preflight_examples.json')*2)
            eval_peak=torch.tensor([torch.cuda.max_memory_allocated()/2**30],device=trainer.args.device)
            torch.distributed.all_reduce(eval_peak,op=torch.distributed.ReduceOp.MAX)
            if rank==0:
                write(out/'validation_probe.json',{'passed':True,'batch_per_gpu':cfg.get('validation_batch_per_gpu',1),
                    'peak_allocated_gib_all_ranks':eval_peak.item(),'metrics':evaluation,'quality_evaluation':False})
                write(out/'status.json',{'state':'benchmark_complete','step':trainer.state.global_step,'validation_probe_passed':True})
        return
    # Trainer has reloaded the best validation checkpoint at this point.
    trainer.save_model(str(out/'best_checkpoint'));processor.save_pretrained(out/'best_checkpoint') if rank==0 else None
    if rank==0:
        best_step=int(Path(trainer.state.best_model_checkpoint).name.split('-')[-1])
        write(out/'best_checkpoint/checkpoint_meta.json',{'checkpoint_type':'best','step':best_step,
              'epoch':best_step/math.ceil(len(train)/(cfg['world_size']*cfg['batch_per_gpu']*(2 if args.smoke else cfg['gradient_accumulation']))),
              'val_loss':trainer.state.best_metric})
        write(out/'train_summary.json',{'training_samples':len(train),'validation_samples':len(val),'epochs':trainer.state.epoch,
              'optimization_steps':trainer.state.global_step,'world_size':training_args.world_size,'best_step':best_step,
              'best_val_loss':trainer.state.best_metric,'seconds':time.time()-start,'metrics':result.metrics,
              'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
              'recovery':read(out/'recovery.json') if (out/'recovery.json').exists() else None,
              'runtime_scope':'This invocation only; earlier interrupted runtime is in archived logs' if resume else 'Entire invocation'})
        write(out/'status.json',{'state':'complete','step':trainer.state.global_step,'best_step':best_step,'seconds':time.time()-start})

if __name__=='__main__':main()
