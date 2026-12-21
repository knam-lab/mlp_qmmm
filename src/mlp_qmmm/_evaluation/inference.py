"""Evaluation: inference implementation."""
from __future__ import annotations

from mlp_qmmm.core.contracts import prediction_key, region_key
from mlp_qmmm.core.data import collate_flex, collate_static
from mlp_qmmm.core.normalization import reference_for
from mlp_qmmm.core.geometry import prepare_batch, rotation_matrix
from mlp_qmmm.core.metrics import choose_mask, normalize_shapes, unit_for
import numpy as np
import time
import torch


def forward(model,batch,inputs, *, compute_mm_esp=True):
    kwargs = {"compute_mm_esp": compute_mm_esp} if getattr(model, "supports_optional_mm_esp", False) else {}
    with torch.enable_grad(): out=model(*[batch[k] for k in inputs], **kwargs)
    if not isinstance(out,dict): raise TypeError('Model must return a dictionary')
    return out


def physical(key,x,norm,prediction):
    x=x.detach().cpu().numpy().astype(np.float64)
    if key in ('energy','dE'): return x*norm['scale_eV']+norm['reference_eV']
    if prediction and region_key(key) and ('grad' in key or key.endswith('_esp')): return x*norm['scale_eV']
    return x


def collect(model,dataset,keys,masks,inputs,norm,device,flex,c,center):
    collate=collate_flex if flex else collate_static
    result={k:[] for k in keys}
    loader=torch.utils.data.DataLoader(dataset,batch_size=c['batch_size'],shuffle=False,collate_fn=collate)
    for step,cpu in enumerate(loader):
        b=prepare_batch(cpu,device,center=center,rotate=False); out=forward(model,b,inputs,compute_mm_esp="mm_esp" in keys)
        for k in keys:
            p,t=normalize_shapes(out[prediction_key(out,k)],b['targets'][k]); mask=choose_mask(k,b,masks,p).detach().cpu().numpy()
            p,t=physical(k,p,norm,True),physical(k,t,norm,False)
            r=region_key(k)
            for i in range(len(cpu['qm_coords']) if not flex else cpu['num_graphs']):
                frame=dataset.frames[step*c['batch_size']+i]
                if r:
                    if flex: ix=cpu[r+'_batch'].numpy()==i; pp,tt,mm=p[ix],t[ix],mask[ix]
                    else:
                        n=len(frame[r+'_coords']); pp,tt,mm=p[i,:n],t[i,:n],mask[i,:n]
                else:
                    pp,tt,mm=p[i],t[i],mask[i]
                    if k in ("energy","dE"):
                        delta=reference_for(frame,norm)-norm["reference_eV"]
                        pp,tt=pp+delta,tt+delta
                if not np.isfinite(pp[mm]).all() or not np.isfinite(tt[mm]).all(): raise ValueError(f'Nonfinite active {k} predictions or targets')
                result[k].append((pp,tt,mm))
        print(f'  Evaluation {step+1}/{len(loader)} batches',flush=True)
    return result


def clone_batch(b):
    return {k: v.detach().clone() if isinstance(v,torch.Tensor) else clone_batch(v) if isinstance(v,dict) else v for k,v in b.items()}


def diagnostics(model,dataset,inputs,device,flex,c,norm,center):
    collate=collate_flex if flex else collate_static
    opt=c['symmetry']; checks=[]; rng=np.random.default_rng(c['seed'])
    def detached(b): return {k:v.detach() for k,v in forward(model,b,inputs).items()}
    if opt['enabled']:
        for i in range(min(len(dataset),opt['frames'])):
            b=prepare_batch(collate([dataset[i]]),device,center=center,rotate=False)
            base=detached(clone_batch(b)); dtype=b['qm_coords'].dtype
            for kind in ('translation','rotation','reflection','permutation'):
                if not opt[kind]:continue
                work=clone_batch(b); R=None; indices={}
                if kind=='translation':
                    shift=torch.tensor([1.3,-2.1,.7],dtype=dtype,device=device)
                    for r in ('qm','mm'):work[r+'_coords']=work[r+'_coords']+shift
                elif kind in ('rotation','reflection'):
                    R=rotation_matrix(dtype,device) if kind=='rotation' else torch.diag(torch.tensor([-1.,1.,1.],device=device,dtype=dtype))
                    for r in ('qm','mm'):work[r+'_coords']=work[r+'_coords']@R
                else:
                    for r in ('qm','mm'):
                        axis=0 if flex else 1; n=work[r+'_coords'].shape[axis]
                        ix=torch.as_tensor(rng.permutation(n),dtype=torch.long,device=device);indices[r]=ix
                        for k in inputs:
                            if region_key(k)==r:work[k]=work[k].index_select(axis,ix)
                pred=detached(work)
                for k in ('energy','qm_grad','mm_grad','mm_esp','mm_espgrad_d'):
                    if k not in base or k not in pred:continue
                    expected=base[k]; r=region_key(k)
                    if r and kind=='permutation': expected=expected.index_select(0 if flex else 1,indices[r])
                    if R is not None and r and 'grad' in k:expected=expected@R
                    diff=(pred[k]-expected).abs(); scale=norm['scale_eV']
                    checks.append(dict(frame=i,transform=kind,key=k,max_abs=float(diff.max().cpu())*scale if diff.numel() else 0.,unit=unit_for(k,'ev')[1]))
    opt=c['benchmark']; bench=None
    if opt['enabled']:
        b=prepare_batch(collate([dataset[i] for i in range(min(len(dataset),c['batch_size']))]),device,center=center,rotate=False)
        def sync():
            if device.type=='cuda':torch.cuda.synchronize(device)
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        for _ in range(opt['warmup']): detached(clone_batch(b));sync()
        times=[]
        for _ in range(opt['repeats']):
            work=clone_batch(b);sync(); start=time.perf_counter(); detached(work);sync();times.append((time.perf_counter()-start)*1000)
        n=min(len(dataset),c['batch_size']); bench=dict(batch_frames=n,device=str(device),warmup=opt['warmup'],repeats=opt['repeats'],median_ms=float(np.median(times)),mean_ms=float(np.mean(times)),p95_ms=float(np.percentile(times,95)),frames_per_second=float(n*1000/np.median(times)),peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None,scope='full forward including autograd derivatives; excludes collation and host-to-device transfer; eager FP32 unless export uses another dtype')
    return checks,bench
