"""Equivalent assistant-only SFT loss and globally coordinated sample ordering."""
import random
import torch
from torch.utils.data import Sampler
import torch.nn.functional as F


def supervised_positions(labels):
    # A logit at position t predicts the label at t+1, including every assistant turn.
    return torch.nonzero((labels[:, 1:] != -100).any(dim=0), as_tuple=False).flatten()


def example_mean_cross_entropy(logits, targets):
    if not torch.is_grad_enabled():
        # Evaluation needs no saved softmax tensors. Process only valid targets,
        # one example at a time, so a large validation batch does not create a
        # batch-by-sequence-by-vocabulary FP32 temporary.
        values=[]
        for scores, labels in zip(logits,targets):
            valid=labels!=-100
            if not bool(valid.any()):raise ValueError('Every example needs a supervised target')
            values.append(F.cross_entropy(scores[valid].float(),labels[valid]))
        return torch.stack(values).mean()
    losses = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                             targets.reshape(-1), ignore_index=-100, reduction='none')
    counts = (targets != -100).sum(dim=1)
    if not bool((counts > 0).all()):
        raise ValueError('Every example needs a supervised target')
    return (losses.view_as(targets).sum(dim=1) / counts).mean()


class _ChunkedExampleCrossEntropy(torch.autograd.Function):
    """Exact first-order CE without saving a full FP32 softmax tensor."""
    @staticmethod
    def forward(ctx, logits, targets, chunk_size):
        counts=(targets!=-100).sum(dim=1)
        if not bool((counts>0).all()):raise ValueError('Every example needs a supervised target')
        ctx.save_for_backward(logits,targets,counts)
        ctx.chunk_size=chunk_size
        loss=logits.new_zeros((),dtype=torch.float32)
        for scores,labels,count in zip(logits,targets,counts):
            indices=torch.nonzero(labels!=-100,as_tuple=False).flatten()
            for ids in indices.split(chunk_size):
                loss+=F.cross_entropy(scores[ids].float(),labels[ids],reduction='sum')/count/len(targets)
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        logits,targets,counts=ctx.saved_tensors
        gradient=torch.zeros_like(logits)
        for output,scores,labels,count in zip(gradient,logits,targets,counts):
            indices=torch.nonzero(labels!=-100,as_tuple=False).flatten()
            for ids in indices.split(ctx.chunk_size):
                probability=torch.softmax(scores[ids].float(),dim=-1)
                probability[torch.arange(len(ids),device=ids.device),labels[ids]]-=1
                probability*=grad_output/count/len(targets)
                output[ids]=probability.to(output.dtype)
        return gradient,None,None


def chunked_example_cross_entropy(logits,targets,chunk_size=64):
    if chunk_size<=0:raise ValueError('chunk_size must be positive')
    return _ChunkedExampleCrossEntropy.apply(logits,targets,chunk_size)


class CoordinatedSampler(Sampler):
    """Keep each global optimizer batch unchanged, balance its microbatches across ranks.

    Accelerate shards successive per-device batches across ranks. Each consecutive
    world_size * per_device_batch indices therefore forms one global microbatch.
    No samples are repeated here; Accelerate may pad the final distributed batch.
    """
    def __init__(self, lengths, image_counts, world_size, per_device_batch,
                 accumulation, seed, balanced=True):
        self.lengths = lengths; self.image_counts = image_counts
        self.world_size = world_size; self.batch = per_device_batch
        self.micro = world_size * per_device_batch
        self.global_batch = self.micro * accumulation
        self.seed = seed; self.epoch = 0; self.balanced = balanced

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self))); rng.shuffle(order)
        return iter(self.balance_order(order,rng))

    def balance_order(self,order,rng):
        if not self.balanced:
            return order
        result = []
        for start in range(0, len(order), self.global_batch):
            window = order[start:start + self.global_batch]
            window.sort(key=lambda i: (self.image_counts[i], self.lengths[i]))
            full = len(window) // self.micro * self.micro
            chunks = [window[j:j+self.micro] for j in range(0, full, self.micro)]
            rng.shuffle(chunks)
            for chunk in chunks:
                rank_batches = [chunk[j:j+self.batch] for j in range(0, self.micro, self.batch)]
                rng.shuffle(rank_batches)
                result.extend(i for batch in rank_batches for i in batch)
            result.extend(window[full:])
        return result


class CoreThenExtensionsSampler(CoordinatedSampler):
    """Three exposures per row: core twice, then core once plus extensions thrice.

    The plan is sliced into three equally sized virtual epochs. This preserves
    the baseline's loader length, optimizer steps and continuous LR schedule.
    Accelerate applies its usual final distributed microbatch padding.
    """
    def __init__(self,lengths,image_counts,extension_flags,world_size,per_device_batch,
                 accumulation,seed,balanced=True):
        super().__init__(lengths,image_counts,world_size,per_device_batch,accumulation,seed,balanced)
        assert len(extension_flags)==len(lengths)
        core=[i for i,x in enumerate(extension_flags) if not x]
        extension=[i for i,x in enumerate(extension_flags) if x]
        assert core and extension,'Curriculum requires both core and extension tasks'
        rng=random.Random(seed);order=[]
        for _ in range(2):
            part=list(core);rng.shuffle(part);order.extend(part)
        self.core_prefix_examples=len(order)
        tail=list(core)+extension*3;rng.shuffle(tail);order.extend(tail)
        assert len(order)==3*len(lengths)
        self.curriculum_order=order

    def __iter__(self):
        assert 0<=self.epoch<3,'This curriculum is defined for exactly three virtual epochs'
        n=len(self);order=self.curriculum_order[self.epoch*n:(self.epoch+1)*n]
        return iter(self.balance_order(order,random.Random(self.seed+self.epoch)))
