import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/spectral_llm'))
from spectral_llm.training.vl_baseline import assistant_labels
from spectral_llm.training.vl_baseline import vl_optimizer_groups


def test_only_assistant_answer_is_supervised():
    ids=torch.tensor([[1,99,7,8,9,42,43,0],[1,7,8,9,50,0,0,0]])
    mask=ids.ne(0).long()
    labels=assistant_labels(ids,mask,[7,8,9],99)
    assert labels.tolist()==[[-100,-100,-100,-100,-100,42,43,-100],[-100,-100,-100,-100,50,-100,-100,-100]]


def test_missing_assistant_turn_rejected():
    import pytest
    with pytest.raises(ValueError):assistant_labels(torch.tensor([[1,2,3]]),torch.ones(1,3),[7,8,9],99)


def test_full_vision_optimizer_has_disjoint_rates_and_complete_coverage():
    from types import SimpleNamespace
    names=['model.language_model.lora_A.default.weight',
           'model.visual.modules_to_save.default.merger.linear_fc1.weight',
           'model.visual.modules_to_save.default.blocks.0.attn.qkv.weight',
           'model.visual.original_module.blocks.0.attn.qkv.weight']
    params=[torch.nn.Parameter(torch.ones(2),requires_grad=i<3) for i in range(4)]
    model=SimpleNamespace(named_parameters=lambda:iter(zip(names,params)))
    cfg={'llm_learning_rate':5e-5,'merger_learning_rate':2e-4,'vision_learning_rate':5e-6,
         'weight_decay':0.01,'unfreeze_vision_encoder':True}
    groups=vl_optimizer_groups(model,cfg)
    assert {g['name']:g['lr'] for g in groups}=={'llm_lora':5e-5,'visual_mergers':2e-4,'vision_encoder':5e-6}
    assigned=[id(p) for g in groups for p in g['params']]
    assert len(assigned)==len(set(assigned))==3
    assert set(assigned)=={id(p) for p in params if p.requires_grad}


def test_frozen_vision_optimizer_keeps_merger_learning_rate():
    from types import SimpleNamespace
    names=['model.language_model.lora_B.default.weight',
           'model.visual.merger.modules_to_save.default.linear_fc1.weight',
           'model.visual.deepstack_merger_list.0.modules_to_save.default.linear_fc1.weight']
    params=[torch.nn.Parameter(torch.ones(2)) for _ in names]
    model=SimpleNamespace(named_parameters=lambda:iter(zip(names,params)))
    groups=vl_optimizer_groups(model,{'llm_learning_rate':5e-5,'merger_learning_rate':2e-4,'weight_decay':0.01})
    assert len(groups)==2
    assert len(groups[1]['params'])==2 and groups[1]['lr']==2e-4
