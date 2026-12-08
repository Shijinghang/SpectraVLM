from collections import Counter
import pytest
from spectral_llm.training.efficient_sft import CoreThenExtensionsSampler


def make_sampler():
    n=997
    return CoreThenExtensionsSampler([200+(i*31)%2000 for i in range(n)],
        [i%3 for i in range(n)],[i%23==0 for i in range(n)],4,2,12,20261018)


def test_curriculum_keeps_exact_total_exposure_and_global_batches():
    sampler=make_sampler();n=len(sampler);all_epochs=[]
    for epoch in range(3):
        sampler.set_epoch(epoch);order=list(sampler);all_epochs.extend(order)
        raw=sampler.curriculum_order[epoch*n:(epoch+1)*n]
        assert len(order)==n
        for start in range(0,n,96):
            assert Counter(order[start:start+96])==Counter(raw[start:start+96])
    assert Counter(all_epochs)==Counter({i:3 for i in range(n)})
    assert all(i%23!=0 for i in sampler.curriculum_order[:sampler.core_prefix_examples])
    tail=sampler.curriculum_order[sampler.core_prefix_examples:]
    assert all(Counter(tail)[i]==(3 if i%23==0 else 1) for i in range(n))


def test_curriculum_resume_epoch_is_reproducible():
    sampler=make_sampler();sampler.set_epoch(2)
    resumed=make_sampler();resumed.set_epoch(2)
    assert list(sampler)==list(resumed)
    resumed.set_epoch(3)
    with pytest.raises(AssertionError):list(resumed)
