import sys
from pathlib import Path
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/spectral_llm'))
from spectral_llm.training.efficient_sft import supervised_positions,example_mean_cross_entropy,CoordinatedSampler
from spectral_llm.training.efficient_sft import chunked_example_cross_entropy


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_chunked_ce_preserves_loss_and_gradient_with_masked_turns(dtype):
    torch.manual_seed(41)
    scores=(torch.randn(3,23,127)*4).to(dtype).requires_grad_()
    labels=torch.randint(0,127,(3,23));labels[0,:13]=-100;labels[1,3:19]=-100;labels[2,::2]=-100
    reference=example_mean_cross_entropy(scores,labels)
    expected=torch.autograd.grad(reference*2.7,scores,retain_graph=True)[0]
    actual=chunked_example_cross_entropy(scores,labels,5)
    gradient=torch.autograd.grad(actual*2.7,scores)[0]
    torch.testing.assert_close(actual,reference,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(gradient,expected,rtol=.008 if dtype==torch.bfloat16 else 1e-5,atol=1e-6)
    assert (gradient[labels==-100]==0).all()


def test_selected_logits_preserve_example_mean_loss_and_gradients():
    torch.manual_seed(17)
    hidden=torch.randn(3,15,7,requires_grad=True)
    head=torch.randn(19,7,requires_grad=True)
    labels=torch.full((3,15),-100,dtype=torch.long)
    labels[0,4:7]=torch.tensor([1,2,3]);labels[0,10:14]=torch.tensor([4,5,6,7])
    labels[1,8:10]=torch.tensor([8,9]);labels[2,12:15]=torch.tensor([10,11,12])
    full=example_mean_cross_entropy(hidden[:,:-1]@head.T,labels[:,1:])
    grads=torch.autograd.grad(full,(hidden,head),retain_graph=True)
    selected=supervised_positions(labels)
    reduced=example_mean_cross_entropy(hidden[:,selected]@head.T,labels[:,selected+1])
    reduced_grads=torch.autograd.grad(reduced,(hidden,head))
    torch.testing.assert_close(full,reduced)
    for a,b in zip(grads,reduced_grads):torch.testing.assert_close(a,b)
    with torch.no_grad():
        evaluation=example_mean_cross_entropy(hidden[:,selected]@head.T,labels[:,selected+1])
    torch.testing.assert_close(evaluation,reduced)
    # Changing unsupervised labels/logits is not allowed to change the loss.
    assert len(selected)<14


def test_sampler_preserves_each_global_batch_and_epoch_coverage():
    sizes=[200+(i*31)%2000 for i in range(997)]
    image_counts=[i%3 for i in range(997)]
    random=CoordinatedSampler(sizes,image_counts,6,1,16,22,balanced=False)
    one=CoordinatedSampler(sizes,image_counts,6,1,16,22)
    two=CoordinatedSampler(sizes,image_counts,6,2,8,22)
    a,b,c=list(random),list(one),list(two)
    assert sorted(a)==sorted(b)==sorted(c)==list(range(997))
    for start in range(0,997,96):
        assert set(a[start:start+96])==set(b[start:start+96])==set(c[start:start+96])
    assert b==list(one)
    one.set_epoch(1)
    assert b!=list(one) and sorted(one)==list(range(997))
