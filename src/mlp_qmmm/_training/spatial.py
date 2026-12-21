"""Frame-local spatial weighting and diagnostics. Distances use Å, no PBC."""
import math
import torch


def validate(t, flex, uncertainty):
    name = t.get('mode', 'trainer-flex' if flex else 'trainer-static')
    if name == 'trainer0-staticv4':
        name = t['mode'] = 'trainer-staticv4'
    standard = 'trainer-flex' if flex else 'trainer-static'
    if name not in (standard,standard+'v4'):
        raise ValueError('trainer.mode must match the model layout')
    if name == standard:
        if any(t.get(k) for k in ('mm_distance_weighting','mm_tail_fraction','adaptive_balance','gradient_norm_interval','spatial_metrics')):
            raise ValueError('Spatial options require a v4 trainer')
        return
    for key,default in dict(mm_distance_weighting=True,mm_radius=5.,mm_power=4.,mm_floor=.05,
                            mm_top_k=16,mm_tail_fraction=.1,spatial_metrics=True,
                            gradient_norm_interval=0,adaptive_balance=False,
                            qm_top_k=4,qm_tail_fraction=.2).items():
        t.setdefault(key,default)
    for key in ('mm_distance_weighting','spatial_metrics','adaptive_balance'):
        if type(t[key]) is not bool:
            raise ValueError('Invalid trainer.'+key)
    for key in ('mm_top_k','qm_top_k','gradient_norm_interval'):
        if type(t[key]) is not int or t[key] < (0 if key=='gradient_norm_interval' else 1):
            raise ValueError('Invalid trainer.'+key)
    for key in ('mm_radius','mm_power','mm_floor','mm_tail_fraction'):
        if not math.isfinite(float(t[key])):
            raise ValueError('Nonfinite trainer.'+key)
    if not (t['mm_radius']>0 and t['mm_power']>0 and 0<t['mm_floor']<=1 and 0<=t['mm_tail_fraction']<=1):
        raise ValueError('Invalid MM radius, exponent, weight floor or tail fraction')
    if t['adaptive_balance'] and uncertainty:
        raise ValueError('Select either adaptive gradient balancing or uncertainty weighting')


@torch.no_grad()
def distances(batch):
    """Chunk site pairs, including for packed graphs with empty environments."""
    q,m=batch['qm_coords'].detach(),batch['mm_coords'].detach()
    def nearest(x,y):
        if not len(y):
            return y.new_empty(0)
        return torch.cat([torch.cdist(chunk,x,compute_mode='donot_use_mm_for_euclid_dist').amin(-1)
                          for chunk in y.split(max(1,min(8192,524288//max(1,len(x)))))])
    if 'num_graphs' not in batch:
        return torch.stack([nearest(x,y) for x,y in zip(q,m)])
    result=m.new_empty(m.shape[0])
    for i in range(batch['num_graphs']):
        sel=batch['mm_batch']==i
        result[sel]=nearest(q[batch['qm_batch']==i],m[sel])
    return result


def mm_objective(raw,mask,batch,d,t):
    """Average within frames before combining frames. Top-k ranks by raw per-site error."""
    scores=torch.where(mask,raw,0.).sum(-1)/mask.sum(-1).clamp_min(1)
    active=mask.any(-1)
    if t['mm_distance_weighting']:
        weights=t['mm_floor']+(1-t['mm_floor'])/(1+(d/t['mm_radius']).pow(t['mm_power']))
    else:
        weights=torch.ones_like(scores)
    weights=torch.where(active,weights,0.)
    if 'num_graphs' in batch:
        groups=(batch['mm_batch']==i for i in range(batch['num_graphs']))
    else:
        groups=range(len(scores))
    total=raw.new_zeros(())
    count=raw.new_zeros(())
    for idx in groups:
        s,w,a=scores[idx],weights[idx],active[idx]
        mean=(w*s).sum()/w.sum().clamp_min(1e-20)
        frac=t['mm_tail_fraction']
        if frac and s.numel():
            pick=s.masked_fill(~a,-1.).topk(min(t['mm_top_k'],len(s))).indices
            tail=(w[pick]*s[pick]).sum()/w[pick].sum().clamp_min(1e-20)
            mean=(1-frac)*mean+frac*tail
        mass = a.any().float() if t.get("mm_equal_frame_weight",True) else mask[idx].sum().float()
        total=total+mean*mass
        count=count+mass
    return total/count.clamp_min(1)


class Diagnostics:
    def __init__(self):
        self.sums={}

    @torch.no_grad()
    def record(self,key,residual,mask,selector):
        ok=mask & selector.unsqueeze(-1)
        value=torch.stack([torch.where(ok,residual.square(),0.).sum(),ok.sum()]).double()
        self.sums[key]=self.sums.get(key,0)+value

    def finish(self):
        result={}
        for key,v in self.sums.items():
            sq,n=v.tolist()
            result[key]={'components':int(n),'rmse':math.sqrt(sq/n) if n else None}
        return result


def balance(terms,params,adaptive,record,cosines=None):
    """Pre-clip norms on weighted tasks. Factors are detached and bounded."""
    norms={}
    previous={}
    for k,v in terms.items():
        if v.requires_grad:
            grads=torch.autograd.grad(v,params,retain_graph=True,allow_unused=True)
            squares=[g.detach().float().square().sum() for g in grads if g is not None]
            if squares:
                norms[k]=torch.stack(squares).sum().sqrt()
                if record and cosines is not None:
                    for name, other in previous.items():
                        dot=sum((a.detach().float()*b.float()).sum() for a,b in zip(grads,other)
                                if a is not None and b is not None)
                        denominator=norms[name]*norms[k]
                        cosines[name+"|"+k]=float(dot/denominator) if denominator>0 else None
                    previous[k]=[g.detach() if g is not None else None for g in grads]
    if not norms:
        return sum(terms.values()),{}
    vals=torch.stack(list(norms.values()))
    target=vals.sum()/(vals>0).sum().clamp_min(1)
    factors={k:(target/v.clamp_min(1e-20)).clamp(.25,4.) for k,v in norms.items()} if adaptive else {}
    return sum(v*factors.get(k,1.) for k,v in terms.items()),({k:float(v) for k,v in norms.items()} if record else {})
