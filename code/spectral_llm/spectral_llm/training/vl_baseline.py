"""Image-based Qwen3-VL baseline with unchanged QA targets and assistant-only loss."""
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from peft import LoraConfig,TaskType,get_peft_model,PeftModel
from spectral_llm.common.paths import WORKSPACE_ROOT

ROOT=Path(WORKSPACE_ROOT)


def make_processor(model_path,enable_thinking=None):
    processor=AutoProcessor.from_pretrained(str(ROOT/model_path),local_files_only=True)
    processor.tokenizer.padding_side='right'
    # Preserve the fixed chart resolution: 1536*512 / 32^2 = 768 merged visual tokens.
    processor.image_processor.size={'shortest_edge':1536*512,'longest_edge':1536*512}
    processor._vl_enable_thinking=enable_thinking
    return processor


def row_images(row):
    return row.get('images') or ([row['image']] if row.get('image') is not None else [])


def chat_messages(row,answer=True):
    turns=row['messages']
    if not answer and turns[-1]['role']=='assistant':turns=turns[:-1]
    assert turns[-1]['role']==('assistant' if answer else 'user')
    messages=[];first=True;expected='user'
    for i,turn in enumerate(turns):
        role=turn['role'];assert isinstance(turn['content'],str)
        if i==0 and role=='system':
            messages.append(dict(turn));continue
        assert role==expected,(role,expected)
        expected='assistant' if role=='user' else 'user'
        content=[]
        if role=='user' and first:
            paths=row_images(row)
            for j,path in enumerate(paths):
                if len(paths)>1:content.append({'type':'text','text':f'Image {chr(65+j)}:'})
                content.append({'type':'image','image':str(ROOT/path)})
            first=False
        content.append({'type':'text','text':turn['content']})
        messages.append({'role':role,'content':content})
    return messages


def assistant_labels(input_ids,attention_mask,marker,image_token_id,end_token_id=None,prefix_tokens=None):
    labels=torch.full_like(input_ids,-100)
    for i,ids in enumerate(input_ids.tolist()):
        positions=[j for j in range(len(ids)-len(marker)+1) if ids[j:j+len(marker)]==marker]
        if not positions:raise ValueError('Expected assistant turn')
        for position in positions:
            start=position+len(marker)
            if prefix_tokens and ids[start:start+len(prefix_tokens)]==prefix_tokens:start+=len(prefix_tokens)
            if end_token_id is None:
                assert len(positions)==1;end=len(ids)
            else:
                end=ids.index(end_token_id,start)+1
                # Preserve the original answer's closing newline, stopping before
                # the next role marker. Qwen templates emit one newline here.
                if end<len(ids):end+=1
            labels[i,start:end]=input_ids[i,start:end]
        # Padding and visual placeholders must never contribute to target loss.
        labels[i,attention_mask[i]==0]=-100;labels[i,input_ids[i]==image_token_id]=-100
        assert (labels[i]!=-100).any()
    return labels


class VLDataCollator:
    def __init__(self,processor,max_length=2048,inference=False,pad_to_multiple_of=None):
        self.processor=processor;self.max_length=max_length;self.inference=inference
        self.pad_to_multiple_of=pad_to_multiple_of
        self.marker=processor.tokenizer.encode('<|im_start|>assistant\n',add_special_tokens=False)
        self.base_marker=list(self.marker)
        self.template_kwargs={}
        if getattr(processor,'_vl_enable_thinking',None) is False:
            self.template_kwargs={'enable_thinking':False}
            # Qwen3.5's native no-thinking prefix belongs to the prompt, not the QA target.
            self.marker=processor.tokenizer.encode('<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False)
        self.image_token=processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        self.end_token=processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    def __call__(self,rows):
        texts=[self.processor.apply_chat_template(chat_messages(r,not self.inference),tokenize=False,add_generation_prompt=self.inference,**self.template_kwargs) for r in rows]
        images=[]
        for r in rows:
            for path in row_images(r):
                with Image.open(ROOT/path) as im:
                    assert im.size==(1536,512)
                    images.append(im.convert('RGB').copy())
        padding_kwargs={'pad_to_multiple_of':self.pad_to_multiple_of} if self.pad_to_multiple_of else {}
        batch=self.processor(text=texts,images=images or None,return_tensors='pt',padding=True,**padding_kwargs)
        assert batch['input_ids'].shape[1]<=self.max_length,'Input would truncate: increase explicit limit'
        expected=sum(len(row_images(r)) for r in rows)*768
        assert int((batch['input_ids']==self.image_token).sum())==expected
        if not self.inference:
            batch['labels']=assistant_labels(batch['input_ids'],batch['attention_mask'],self.base_marker,self.image_token,self.end_token,self.marker[len(self.base_marker):])
        return batch


def configure_qwen35_fast_kernels(cfg):
    if not cfg.get('fla_a100_conservative_autotune'):
        return
    import triton
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64
    from fla.ops.common.chunk_o import chunk_bwd_kernel_dqkwg
    assert torch.cuda.get_device_capability() == (8,0), 'This tuning configuration is validated on A100 only'
    # Large candidate schedules can OOM during tuning with the full model resident.
    # Restrict launch geometry only; keep upstream forward/backward mathematics.
    tuner=chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64.fn
    tuner.configs=[triton.Config({'BV':32},num_warps=4,num_stages=2)]
    tuner.cache.clear()
    # The dq/ dk/ dw/ dg backward tuner is separate from the state-gradient
    # tuner above. Its larger schedules can also exhaust device memory while
    # benchmarking with the model resident. A single upstream-valid launch
    # configuration avoids that transient benchmark without changing the math.
    tuner=chunk_bwd_kernel_dqkwg.fn
    tuner.configs=[triton.Config({},num_warps=4,num_stages=2)]
    tuner.cache.clear()


def load_vl(cfg,adapter=None):
    model_class=Qwen3VLForConditionalGeneration
    if cfg.get('model_type')=='qwen3_5':
        from transformers import Qwen3_5ForConditionalGeneration
        if cfg.get('require_fast_kernels'):
            from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available
            assert is_fast_path_available,'Qwen3.5 fused kernels required; use the verified qwen35-fast-cu124 environment'
        configure_qwen35_fast_kernels(cfg)
        model_class=Qwen3_5ForConditionalGeneration
    model=model_class.from_pretrained(str(ROOT/cfg['model']),local_files_only=True,
                        dtype=torch.bfloat16,attn_implementation=cfg.get('attention_implementation','sdpa'))
    if adapter:
        return PeftModel.from_pretrained(model,str(adapter),is_trainable=False).to(dtype=torch.bfloat16)
    if cfg.get('initial_adapter'):
        model=PeftModel.from_pretrained(model,str(ROOT/cfg['initial_adapter']),is_trainable=True)
        for name,param in model.named_parameters():
            if param.requires_grad:param.data=param.data.float()
        assert any('lora_' in n and p.requires_grad for n,p in model.named_parameters())
        assert any('.visual.modules_to_save.default.blocks.' in n and p.requires_grad for n,p in model.named_parameters())
        model.config.use_cache=False
        return model
    # Target only language projections. The frozen vision transformer uses qkv/proj.
    modules=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
    merger_names=['merger',*[f'deepstack_merger_list.{i}' for i in range(3)]]
    if cfg.get('model_type')=='qwen3_5':
        modules=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)|mlp\.(gate_proj|up_proj|down_proj))'
        merger_names=['merger']
    if cfg.get('unfreeze_vision_encoder'):
        assert cfg.get('model_type')=='qwen3_5', 'Full vision saving is validated for Qwen3.5'
        # Save the entire trained vision tower, including its merger, with PEFT.
        # Do not also wrap the nested merger: that would duplicate saved modules.
        merger_names=['visual']
    config=LoraConfig(r=cfg['lora_r'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],
                      target_modules=modules,modules_to_save=merger_names,bias='none',task_type=TaskType.CAUSAL_LM)
    model=get_peft_model(model,config)
    if cfg.get('unfreeze_vision_encoder') and not cfg.get('deepspeed_zero3'):
        # BF16 parameters alone can round away 5e-6 updates. Keep trainable vision
        # parameters and AdamW state in FP32; forward matmuls still use BF16 AMP.
        for name,param in model.named_parameters():
            if param.requires_grad and '.visual.modules_to_save.' in name:
                param.data=param.data.float()
    assert any('lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    expected_merger=('visual.modules_to_save.default.merger' if cfg.get('unfreeze_vision_encoder')
                     else 'merger.modules_to_save' if cfg.get('model_type')=='qwen3_5'
                     else 'deepstack_merger_list.0.modules_to_save')
    assert any(expected_merger in n for n,p in model.named_parameters() if p.requires_grad)
    if cfg.get('model_type')=='qwen3_5':
        assert any('linear_attn.in_proj_qkv.lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    assert all(('lora_' in n or 'modules_to_save' in n) for n,p in model.named_parameters() if p.requires_grad)
    if cfg.get('unfreeze_vision_encoder'):
        assert any('visual.modules_to_save.default.blocks.' in n for n,p in model.named_parameters() if p.requires_grad)
    model.config.use_cache=False
    return model


def vl_optimizer_groups(model,cfg):
    buckets={'llm_lora':[], 'visual_mergers':[], 'vision_encoder':[]}
    seen=set()
    for name,param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'lora_' in name:
            group='llm_lora'
        elif '.visual.' in name and 'modules_to_save' in name:
            group='visual_mergers' if '.merger.' in name or '.deepstack_merger_list.' in name else 'vision_encoder'
        else:
            raise ValueError(f'Unassigned trainable parameter: {name}')
        assert id(param) not in seen
        seen.add(id(param));buckets[group].append(param)
    assert buckets['llm_lora'] and buckets['visual_mergers']
    assert bool(buckets['vision_encoder'])==bool(cfg.get('unfreeze_vision_encoder'))
    rates={'llm_lora':cfg['llm_learning_rate'],'visual_mergers':cfg['merger_learning_rate'],
           'vision_encoder':cfg.get('vision_learning_rate',0)}
    groups=[]
    for name,params in buckets.items():
        if params:
            assert rates[name]>0
            groups.append({'params':params,'lr':rates[name],'name':name,'weight_decay':cfg['weight_decay']})
    return groups
