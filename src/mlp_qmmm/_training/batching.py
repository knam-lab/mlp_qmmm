"""Training: batching implementation."""
from __future__ import annotations

from torch.utils.data import Sampler
from torch.utils.data import Subset
import math
import random


class BudgetBatchSampler(Sampler[list[int]]):
    """Greedy packing under size budgets, with stable batch count for OneCycle.

    Membership is formed once (randomized for training); batch and within-batch
    order are shuffled per epoch. Counts are upper bounds on candidate pairs,
    not actual cutoff-selected edges. Indices are local to a Subset.
    """
    KEYS = ("max_qm_atoms_per_batch", "max_qq_pairs_per_batch", "max_qmmm_pairs_per_batch")

    def __init__(self, subset: Subset, cfg: dict, *, shuffle: bool, seed: int, order=None, buckets=None, slot_costs=None):
        self.shuffle = shuffle
        self.rng = random.Random(seed)
        self.batches: list[list[int]] = []
        limits = [int(cfg["batch_size"])] + [int(cfg[k]) if cfg[k] is not None else math.inf for k in self.KEYS]
        self.buckets = buckets
        order = list(range(len(subset))) if order is None else list(order)
        if shuffle:
            self.rng.shuffle(order)
        current: list[int] = []
        used = [0]*4
        for i in order:
            if slot_costs is not None:
                cost=slot_costs[i]
            elif hasattr(subset.dataset,"size"):
                nq,nm=subset.dataset.size(subset.indices[i])
                cost=[1,nq,nq*(nq-1),nq*nm]
            else:
                sample = subset[i]
                nq, nm = len(sample["qm_coords"]), len(sample["mm_coords"])
                cost = [1,nq,nq*(nq-1),nq*nm]
            if any(c>l for c,l in zip(cost,limits)):
                raise ValueError(f"Frame {i} alone exceeds flexible batch budget: cost={cost}, limit={limits}")
            if current and any(u+c>l for u,c,l in zip(used,cost,limits)):
                self.batches.append(current)
                current,used = [],[0]*4
            current.append(i)
            used = [u+c for u,c in zip(used,cost)]
        if current:
            self.batches.append(current)

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        order = list(range(len(self.batches)))
        if self.shuffle:
            self.rng.shuffle(order)
        pools = {}
        if self.buckets is not None:
            for key, members in self.buckets[1].items():
                pools[key]=[]
        for i in order:
            batch = self.batches[i].copy()
            if self.buckets is not None:
                assigned=[]
                for j in batch:
                    key=self.buckets[0][j]
                    if not pools[key]:
                        pools[key]=self.buckets[1][key].copy(); self.rng.shuffle(pools[key])
                    assigned.append(pools[key].pop())
                batch=assigned
            if self.shuffle:
                self.rng.shuffle(batch)
            yield batch


def balanced_plan(meta, indices, cfg, seed):
    """Fixed per-system quotas; redraw entire systems each epoch with safe worst-case slots."""
    from collections import defaultdict, Counter
    from mlp_qmmm.core.normalization import system
    import numpy as np
    opt=cfg['sampling']; strategy=opt.get('strategy','uniform_frames'); total=int(opt.get('epoch_size') or len(indices))
    groups=defaultdict(list); keys={}; max_cost={}
    for j,i in enumerate(indices):
        m=meta[i]; s=system(m); groups[s].append(j); keys[j]=s
        nq,nm=m['nq'],m['nm']; cost=[1,nq,nq*(nq-1),nq*nm]
        max_cost[s]=[max(a,b) for a,b in zip(max_cost.get(s,[0]*4),cost)]
    if strategy=='uniform_frames' and total==len(indices): return None,None,None,{s:len(v) for s,v in groups.items()}
    names=sorted(groups); sizes=np.array([len(groups[s]) for s in names],float)
    weights={d['name']:float(d.get('weight',1)) for d in cfg.get('datasets',[])}
    w=sizes if strategy=='uniform_frames' else np.ones(len(names)) if strategy=='uniform_systems' else np.sqrt(sizes) if strategy=='sqrt_proportional' else np.array([weights.get(s,1.) for s in names])
    exact=total*w/w.sum(); quota=np.floor(exact).astype(int)
    for k in np.argsort(-(exact-quota))[:total-int(quota.sum())]: quota[k]+=1
    if any(q==0 for q in quota): raise ValueError('epoch_size too small to sample every training system')
    rng=random.Random(seed); order=[]
    for name,n in zip(names,quota):
        remaining=int(n)
        while remaining:
            pool=groups[name].copy(); rng.shuffle(pool); take=min(remaining,len(pool));order+=pool[:take];remaining-=take
    return order,(keys,dict(groups)),{j:max_cost[s] for j,s in keys.items()},{s:int(n) for s,n in zip(names,quota)}
