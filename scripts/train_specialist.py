#!/usr/bin/env python3
"""Native AstroCLIP/AION encoders with class and log(1+z) prediction heads."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from project_utils import ROOT, read, write, sha

DATA=ROOT/'data/baselines/spectrum_v1'
OUT=ROOT/'results/specialists_epoch3'
CLASSES=['STAR','GALAXY','QSO']


class Rows(Dataset):
    def __init__(self, split, kind, task='joint'):
        self.rows=read(DATA/f'{split}.json');self.kind=kind
        if task=='classification':self.rows=[r for r in self.rows if r['class_index']!=-100]
        elif task=='redshift':self.rows=[r for r in self.rows if r['redshift'] is not None]
        self.array=np.load(DATA/('aion_tokens.npy' if kind=='aion' else 'flux.npy'),mmap_mode='r')
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];x=np.array(self.array[r['spectrum_index']],copy=True)
        return {'x':torch.from_numpy(x).long() if self.kind=='aion' else torch.from_numpy(x).unsqueeze(-1),
                'class':r['class_index'],'z':r['redshift'] if r['redshift'] is not None else -1.,'index':i}


class Specialist(nn.Module):
    def __init__(self, kind, task='joint'):
        super().__init__();self.kind=kind;self.task=task
        if kind=='astroclip':
            import astroclip
            checkpoint=torch.load(ROOT/'models/specialists/astroclip/astroclip.ckpt',map_location='cpu',weights_only=False)
            self.encoder=checkpoint['hyper_parameters']['spectrum_encoder']
            weights={k.removeprefix('spectrum_encoder.'):v for k,v in checkpoint['state_dict'].items() if k.startswith('spectrum_encoder.')}
            self.encoder.load_state_dict(weights,strict=True)
            self.encoder.freeze_backbone=False
            self.encoder.requires_grad_(True)
            self.encoder.backbone.head.requires_grad_(False) # Reconstruction head is not used.
            dim=self.encoder.cross_attention.query.shape[-1]
            del checkpoint
        else:
            from aion import AION
            self.encoder=AION.from_pretrained(str(ROOT/'models/specialists/aion-base'),local_files_only=True)
            self.encoder.requires_grad_(False)
            for name,p in self.encoder.named_parameters():
                if name.startswith(('encoder.','encoder_norm.','encoder_embeddings.tok_spectrum_desi.','decoder_proj_context.')):p.requires_grad_(True)
            dim=768
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256),nn.GELU(),nn.Dropout(.1))
        self.classifier=nn.Linear(256,3);self.redshift=nn.Linear(256,1)
        if task=='classification':self.redshift.requires_grad_(False)
        elif task=='redshift':self.classifier.requires_grad_(False)

    def features(self,x):
        if self.kind=='aion':
            return self.encoder.encode({'tok_spectrum_desi':x},num_encoder_tokens=x.shape[1]).mean(1)
        # Equivalent official projection, but preserve batch dimension and avoid
        # upstream CrossAttentionHead indexing attentions[1] when batch size is 1.
        e=self.encoder;tokens=e.backbone(x)['embedding'];ca=e.cross_attention
        a=ca.multihead_attn(query=ca.query.expand(x.shape[0],-1,-1),key=tokens,value=tokens,average_attn_weights=False)[0]
        a=ca.layernorm(ca.dropout(a));return (a+e.mlp(a)).squeeze(1)

    def forward(self,x):
        h=self.head(self.features(x))
        # Keep the final scalar continuous: BF16 log-z rounding alone can impose
        # a ~0.003 normalized-redshift-error floor around common QSO redshifts.
        with torch.autocast('cuda',enabled=False):
            z=F.softplus(self.redshift(h.float()).squeeze(-1))
        return self.classifier(h),z


def loss_vector(output,batch,task='joint'):
    logits,z=output;cls=batch['class'];truez=batch['z'].float();cm=cls!=-100;zm=truez>=0
    if task=='classification':
        assert bool(cm.all()),'Classification-only rows must have class supervision'
        return F.cross_entropy(logits.float(),cls,reduction='none')
    if task=='redshift':
        assert bool(zm.all()),'Redshift-only rows must have redshift supervision'
        return F.smooth_l1_loss(z.float(),torch.log1p(truez),beta=.05,reduction='none')
    assert task=='joint',task
    ce=F.cross_entropy(logits.float(),cls,ignore_index=-100,reduction='none')
    reg=F.smooth_l1_loss(z.float(),torch.log1p(truez.clamp_min(0)),beta=.05,reduction='none')*zm
    return (ce+reg)/(cm.float()+zm.float()).clamp_min(1)


def device_batch(batch):return {k:v.cuda(non_blocking=True) for k,v in batch.items()}


def verify_weights():
    for name in ['astroclip','aion-base']:
        folder=ROOT/'models/specialists'/name;manifest=read(folder/'download_manifest.json')
        for n,info in manifest['files'].items():
            p=folder/n;assert p.stat().st_size==info['size'],p
            if 'lfs' in info:assert sha(p)==info['lfs']['oid'],p


def tokenize():
    from aion.codecs.spectrum import SpectrumCodec
    from aion.modalities import DESISpectrum
    torch.set_num_threads(4);torch.cuda.set_device(0)
    assert not (DATA/'aion_tokenization.json').exists()
    # Upstream codec mixin rewrites HF filenames, but the installed hub mixin
    # fails to resolve those nested config names for a local directory.
    # Instantiate the exact official config and load every tensor strictly.
    from safetensors.torch import load_file
    folder=ROOT/'models/specialists/aion-base/codecs/spectrum'
    codec=SpectrumCodec(**read(folder/'config.json'))
    codec.load_state_dict(load_file(str(folder/'model.safetensors')),strict=True)
    codec=codec.cuda().eval()
    f=np.load(DATA/'flux.npy',mmap_mode='r');v=np.load(DATA/'ivar.npy',mmap_mode='r')
    wave=(3600+.8*torch.arange(7781,device='cuda',dtype=torch.float32)).unsqueeze(0)
    dest=None;start=time.time()
    with torch.inference_mode():
        for i in range(0,len(f),64):
            flux=torch.tensor(np.array(f[i:i+64]),device='cuda');ivar=torch.tensor(np.array(v[i:i+64]),device='cuda')
            # Official codec is frozen and uses native physical flux, ivar, mask and wavelength.
            x=DESISpectrum(flux=flux,ivar=ivar,mask=ivar<=0,wavelength=wave.expand(len(flux),-1))
            tok=codec.encode(x).cpu().numpy()
            assert tok.min()>=0 and tok.max()<32767
            if dest is None:dest=np.lib.format.open_memmap(DATA/'aion_tokens.npy',mode='w+',dtype='int16',shape=(len(f),tok.shape[1]))
            dest[i:i+len(tok)]=tok
            if i%4096==0:print('tokenized',i,'/',len(f),flush=True)
    dest.flush()
    write(DATA/'aion_tokenization.json',{'complete':True,'rows':len(f),'shape':list(dest.shape),'seconds':time.time()-start,
        'input_sha256':{n:sha(DATA/n) for n in ['flux.npy','ivar.npy']},'tokens_sha256':sha(DATA/'aion_tokens.npy'),
        'codec_sha256':sha(ROOT/'models/specialists/aion-base/codecs/spectrum/model.safetensors'),
        'codec_frozen':True,'teacher_labels_used':False,'redshift_tokens_used':False})


@torch.no_grad()
def evaluate(model,dataset,rank,world,batch_size):
    # Uneven, nonpadded evaluation shards prevent double-counting validation/test objects.
    indices=list(range(rank,len(dataset),world));loader=DataLoader(torch.utils.data.Subset(dataset,indices),batch_size=batch_size,num_workers=2,pin_memory=True)
    model.eval();records=[]
    for batch in loader:
        b=device_batch(batch)
        with torch.autocast('cuda',dtype=torch.bfloat16):out=model(b['x'])
        losses=loss_vector(out,b,model.task);cls=out[0].float().argmax(-1);z=torch.expm1(out[1].float())
        assert torch.isfinite(z).all() and torch.isfinite(losses).all()
        records += [{'index':int(i),'class_index':int(c) if model.task!='redshift' else -100,
                     'redshift':float(zz) if model.task!='classification' else None,'loss':float(l)}
                    for i,c,zz,l in zip(b['index'].cpu(),cls.cpu(),z.cpu(),losses.cpu())]
    if world>1:
        gathered=[None]*world;torch.distributed.all_gather_object(gathered,records);records=[r for shard in gathered for r in shard]
    records.sort(key=lambda r:r['index']);assert [r['index'] for r in records]==list(range(len(dataset)))
    return records


def metrics(rows,predictions,task='joint'):
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
    from spectral_llm.evaluation.metrics import regression
    true=[r['class_index'] for r in rows];pred=[r['class_index'] for r in predictions]
    classified=[i for i,y in enumerate(true) if y!=-100]
    answer={'mean_loss':float(np.mean([p['loss'] for p in predictions]))}
    if task!='redshift':answer['classification']={'accuracy':accuracy_score(np.array(true)[classified],np.array(pred)[classified]),
        'macro_f1':f1_score(np.array(true)[classified],np.array(pred)[classified],labels=[0,1,2],average='macro',zero_division=0),
        'confusion_matrix':confusion_matrix(np.array(true)[classified],np.array(pred)[classified],labels=[0,1,2]).tolist(),
        'classes':CLASSES,'n':len(classified)}
    if task!='classification':answer['redshift']={}
    for group in (['ALL','GALAXY','QSO'] if task!='classification' else []):
        pairs=[(r['redshift'],p['redshift']) for r,p in zip(rows,predictions) if r['redshift'] is not None and (group=='ALL' or r['class']==group)]
        answer['redshift'][group]=regression(pairs)
    return answer


def train(kind,smoke=False,task='joint'):
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local);torch.set_num_threads(4)
    if world>1:torch.distributed.init_process_group('nccl')
    seed=20261016;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    base=OUT/kind if task=='joint' else ROOT/'results/specialists_separate_epoch3'/kind/task
    folder=base/('smoke' if smoke else 'training');folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'summary.json').exists(),'Run already complete'
    cfg={'model':kind,'task':task,'epochs':3,'seed':seed,'world_size':world,'batch_per_gpu':32//world,
         'gradient_accumulation':3,'effective_batch':96,'encoder_lr':1e-5,'head_lr':1e-3,'weight_decay':.01,
         'warmup_fraction':.03,'scheduler':'cosine','max_grad_norm':1.,'validation_selection':'minimum mean masked class/log1p-z loss',
         'loss':'Per-row mean of available CE(class) and SmoothL1(log1p(z), beta=0.05); only original supervised fields',
         'encoder_training':'All spectral backbone + CLIP projection for AstroCLIP; all AION encoder, DESI token embedding and context projection; fixed codec; unused decoder frozen',
         'scope':read(DATA/'report.json')['scope'],'spectrum_information':read(DATA/'report.json')['input_policy']}
    assert world*cfg['batch_per_gpu']*cfg['gradient_accumulation']==96
    trainset,valset,testset=[Rows(split,kind,task) for split in ['train','val','test']]
    if task!='joint':
        cfg.update(validation_selection=f'minimum validation {task} loss',
            loss='CE(class) only' if task=='classification' else 'SmoothL1(log1p(z), beta=0.05) only',
            inactive_head_frozen=True,independent_pretrained_encoder_initialization=True,
            row_selection='Original QA rows having the requested supervised field; multiplicity and object splits preserved')
    cfg['counts']={name:len(ds) for name,ds in zip(['train','val','test'],[trainset,valset,testset])}
    if rank==0:
        verify_weights()
        report=read(DATA/'report.json')
        for n,h in report['file_sha256'].items():assert sha(DATA/n)==h,n
        write(folder/'protocol.json',{'config':cfg,'data_sha256':sha(DATA/'report.json'),'script_sha256':sha(__file__),
              'source_revisions':{n:read(ROOT/f'models/specialists/{n}/download_manifest.json')['revision'] for n in ['astroclip','aion-base']}})
    if world>1:torch.distributed.barrier()
    model=Specialist(kind,task).cuda()
    # Verify official AstroCLIP features before fine-tuning and batch-one handling.
    if kind=='astroclip':
        model.eval();x=torch.stack([trainset[i]['x'] for i in range(2)]).cuda()
        with torch.no_grad():
            torch.testing.assert_close(model.features(x),model.encoder(x),rtol=1e-5,atol=1e-5)
            assert model.features(x[:1]).shape==(1,1024)
        del x
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([{'params':[p for p in model.encoder.parameters() if p.requires_grad],'lr':cfg['encoder_lr']},
                               {'params':[p for n,p in model.named_parameters() if not n.startswith('encoder.') and p.requires_grad],'lr':cfg['head_lr']}],weight_decay=cfg['weight_decay'])
    sampler=DistributedSampler(trainset,num_replicas=world,rank=rank,shuffle=True,seed=seed,drop_last=False)
    loader=DataLoader(trainset,batch_size=cfg['batch_per_gpu'],sampler=sampler,num_workers=2,pin_memory=True)
    steps_per_epoch=math.ceil(len(loader)/cfg['gradient_accumulation']);total=steps_per_epoch*3;warmup=math.ceil(total*.03)
    def schedule(step):
        if step<warmup:return (step+1)/warmup
        return .5*(1+math.cos(math.pi*min(1,(step-warmup)/max(1,total-warmup))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    wrapped=torch.nn.parallel.DistributedDataParallel(model,device_ids=[local],find_unused_parameters=False) if world>1 else model
    step=0;best=float('inf');best_epoch=None;start=time.time();gradient_checked=False
    for epoch in range(3):
        model.train();sampler.set_epoch(epoch);optimizer.zero_grad(set_to_none=True);batch_losses=[]
        for micro,batch in enumerate(loader):
            b=device_batch(batch);group_start=(micro//3)*3
            group_examples=min(3*cfg['batch_per_gpu'],len(sampler)-group_start*cfg['batch_per_gpu'])
            sync=(micro+1)%3==0 or micro+1==len(loader)
            with (wrapped.no_sync() if world>1 and not sync else nullcontext()):
                with torch.autocast('cuda',dtype=torch.bfloat16):outputs=wrapped(b['x'])
                losses=loss_vector(outputs,b,task);loss=losses.sum()/group_examples
                assert torch.isfinite(loss),('nonfinite loss',step)
                loss.backward();batch_losses.append(losses.detach().mean())
            if not sync:continue
            norm=torch.nn.utils.clip_grad_norm_(trainable,cfg['max_grad_norm']);assert torch.isfinite(norm)
            if not gradient_checked:
                grads={n:float(p.grad.norm()) for n,p in model.encoder.named_parameters() if p.requires_grad and p.grad is not None}
                assert any(v>0 for v in grads.values()),'Encoder is accidentally frozen'
                active=model.redshift if task=='redshift' else model.classifier
                assert active.weight.grad is not None
                if task!='joint':
                    inactive=model.classifier if task=='redshift' else model.redshift
                    assert inactive.weight.grad is None and not inactive.weight.requires_grad
                if rank==0:write(folder/'gradient_check.json',{'passed':True,'task':task,'encoder_trainable_parameters':sum(p.numel() for p in model.encoder.parameters() if p.requires_grad),
                    'encoder_nonzero_gradient_tensors':sum(v>0 for v in grads.values()),'head_gradients_present':active.weight.grad is not None,
                    'inactive_head_frozen_and_without_gradient':task!='joint',
                    'first_encoder_gradients':dict(list(grads.items())[:8])})
                gradient_checked=True
            optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);step+=1
            stats=torch.stack(batch_losses).mean();batch_losses=[]
            if world>1:torch.distributed.all_reduce(stats);stats/=world
            if rank==0:
                status={'state':'training','epoch':epoch+(micro+1)/len(loader),'step':step,'total_steps':total,'loss':float(stats),'grad_norm_before_clip':float(norm),
                        'encoder_lr':optimizer.param_groups[0]['lr'],'head_lr':optimizer.param_groups[1]['lr'],'elapsed_seconds':time.time()-start}
                write(folder/'status.json',status)
                with (folder/'train_metrics.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
                if step%10==0 or step==1:print(json.dumps(status),flush=True)
            if smoke and step==3:break
        if smoke:
            # Exercise each rank's complete validation shard and serialization.
            predictions=evaluate(model,valset,rank,world,64)
            if rank==0:write(folder/'summary.json',{'passed':True,'steps':step,'validation':metrics(valset.rows,predictions,task),'effective_batch':96,
                                                  'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30})
            if world>1:torch.distributed.destroy_process_group()
            return
        predictions=evaluate(model,valset,rank,world,64);val=metrics(valset.rows,predictions,task)
        if rank==0:
            write(folder/f'validation_epoch{epoch+1}.json',val)
            if val['mean_loss']<best:
                best=val['mean_loss'];best_epoch=epoch+1
                tmp=folder/'best.pt.tmp';torch.save({'model':model.state_dict(),'config':cfg,'epoch':best_epoch,'val_loss':best},tmp);tmp.replace(folder/'best.pt')
        if world>1:torch.distributed.barrier()
    state=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'],strict=True)
    test=evaluate(model,testset,rank,world,64)
    if rank==0:
        predictions=[]
        for row,p in zip(testset.rows,test):
            predictions.append({'sample_id':row['sample_id'],'target_id':row['target_id'],'class':CLASSES[p['class_index']] if task!='redshift' else None,
                'redshift':p['redshift'],'reference_class':row['class'],'reference_redshift':row['redshift']})
        write(folder/'test_predictions.json',predictions);scores=metrics(testset.rows,test,task)
        write(folder/'test_metrics.json',scores)
        write(folder/'summary.json',{'complete':True,'epochs':3,'steps':step,'best_epoch':state['epoch'],'best_val_loss':state['val_loss'],
            'seconds':time.time()-start,'test':scores,'checkpoint_sha256':sha(folder/'best.pt'),'predictions_sha256':sha(folder/'test_predictions.json')})
        write(folder/'status.json',{'state':'complete','epochs':3,'steps':step,'best_epoch':state['epoch']})
    if world>1:torch.distributed.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['tokenize','train']);p.add_argument('--model',choices=['astroclip','aion'])
    p.add_argument('--task',choices=['joint','classification','redshift'],default='joint');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    tokenize() if a.stage=='tokenize' else train(a.model,a.smoke,a.task)
