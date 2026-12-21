#!/usr/bin/env python3
"""Replay an actual dense QM/MM NPZ and stress-test the physical energy surface.

Explicitly use coordinates in Angstrom (or request Bohr conversion). This is a
model-only check, not a substitute for comparing GENESIS forces or reference QM.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('frame',type=Path)
    p.add_argument('--species',type=int,nargs='+',required=True,help='Exact training species vocabulary in model-index order')
    p.add_argument('--coordinate-unit',choices=['angstrom','bohr'],default='angstrom')
    p.add_argument('--scale',type=float,default=1.,help='Only for normalized model_script.pt; use 1 with model_md.pt')
    p.add_argument('--max-mm',type=int,default=None,help='Optional padded deployment capacity')
    p.add_argument('--threads',type=int,default=1);p.add_argument('--fp32',action='store_true')
    p.add_argument('--fd-step',type=float,default=1e-4);p.add_argument('--fd-components',type=int,default=3)
    p.add_argument('--pair',nargs=2,type=int,action='append',help='One-based QM array indices; repeatable. Default: shortest QM pair.')
    p.add_argument('--distances',nargs='+',type=float,default=[.4,.6,.8,1.,1.2,1.5,2.,2.5,3.,4.,5.])
    p.add_argument('--output',type=Path,default=Path('md_validation.json'))
    a=p.parse_args()
    if not np.isfinite(a.scale) or a.scale<=0 or a.fd_step<=0 or a.threads<1 or a.fd_components<0 or any(not np.isfinite(v) or v<=0 for v in a.distances):p.error('Invalid scale, FD step, thread count or scan distance')
    if len(set(a.species))!=len(a.species):p.error('Species must be unique')
    torch.set_num_threads(a.threads);dtype=torch.float32 if a.fp32 else torch.float64
    model=torch.jit.load(str(a.model),map_location='cpu').eval().to(dtype=dtype)
    if getattr(model,'physical_md_export',False) and a.scale!=1:p.error('Physical MD export is already scaled')
    with np.load(a.frame,allow_pickle=False) as f:
        x=np.asarray(f['qm_coords']).reshape(-1,3); y=np.asarray(f['mm_coords']).reshape(-1,3)
        z=np.asarray(f['qm_Z']).reshape(-1); q=np.asarray(f['mm_Q']).reshape(-1)
        nq=int(np.asarray(f['N_qm']).item()) if 'N_qm' in f else len(x)
        nm=int(np.asarray(f['N_mm']).item()) if 'N_mm' in f else len(y)
        mask=np.asarray(f['mm_type']).reshape(-1) if 'mm_type' in f else np.arange(len(y))<nm
        if not (0<nq<=len(x) and 0<=nm<=len(y) and len(z)==len(x) and len(y)==len(q)==len(mask)):
            p.error('Invalid array/count contract')
        if np.any(mask[nm:]>0):p.error('Active MM sites after N_mm')
        x,z=x[:nq],z[:nq];y,q,mask=y[:nm],q[:nm],mask[:nm]
    if not np.isfinite(mask).all() or not np.isfinite(x).all() or not np.isfinite(y[mask>0]).all() or not np.isfinite(q[mask>0]).all():p.error('Nonfinite active coordinates, charges or mask')
    if np.any(z!=z.astype(int)):p.error('Invalid atomic numbers')
    types={z:i for i,z in enumerate(a.species)}; ch=np.array([types[int(v)] for v in z],dtype=np.int64)
    ncap=len(y) if a.max_mm is None else a.max_mm
    if ncap<len(y):p.error('max-mm must cover all supplied MM sites')
    y=np.pad(np.where(mask[:,None]>0,y,0),((0,ncap-len(y)),(0,0)));q=np.pad(np.where(mask>0,q,0),(0,ncap-len(q)));mask=np.pad(mask,(0,ncap-len(mask)))
    unit=.529177210903 if a.coordinate_unit=='bohr' else 1.
    args=[torch.as_tensor(v,dtype=dt).unsqueeze(0) for v,dt in [(x*unit,dtype),(ch,torch.long),(y*unit,dtype),(q,dtype),(mask,dtype)]]
    def evaluate(aa):
        with torch.enable_grad():
            d=model(*[v.detach().clone() for v in aa]);out={k:v.detach()*a.scale for k,v in d.items()}
        if any(not bool(torch.isfinite(v).all()) for v in out.values()):raise ValueError('Nonfinite model output')
        return out
    base=evaluate(args); e=base['energy'].item(); gq=base['qm_grad'][0]; gm=base['mm_grad'][0];
    dist=torch.cdist(args[0][0],args[0][0]);dist.fill_diagonal_(float('inf'))
    pairs=a.pair or ([[int(dist.argmin().item()//nq)+1,int(dist.argmin().item()%nq)+1]] if nq>1 else [])
    mm_active=args[4][0]>0
    report={'model':str(a.model),'frame':str(a.frame),'coordinate_unit_input':a.coordinate_unit,'energy_scale':a.scale,'dtype':str(dtype),'n_qm':nq,'active_mm':int(mm_active.sum()),'mm_capacity':ncap,'energy_eV':e,'max_qm_gradient_eV_A':gq.norm(dim=-1).max().item(),'max_mm_gradient_eV_A':gm.norm(dim=-1).max().item() if ncap else 0.,'net_gradient_eV_A':(gq.sum(0)+gm.sum(0)).tolist(),'mm_weighting_max_abs':(gm-base['mm_espgrad_d'][0]*args[3][0,:,None]).abs().max().item() if ncap else 0.,'finite_differences':[],'pair_scans':[]}
    # Select largest absolute components of each Cartesian gradient.
    for ai,gg,region in [(0,gq,'qm'),(2,gm,'mm')]:
        for flat in gg.abs().flatten().argsort(descending=True)[:a.fd_components].tolist():
            i,j=divmod(flat,3)
            if region=='mm' and not mm_active[i]:continue
            vals=[]
            for sign in (-1,1):
                aa=[v.clone() for v in args];aa[ai][0,i,j]+=sign*a.fd_step;vals.append(evaluate(aa)['energy'].item())
            fd=(vals[1]-vals[0])/(2*a.fd_step);analytic=gg[i,j].item()
            report['finite_differences'].append(dict(region=region,index=i+1,component=j,analytic_eV_A=analytic,fd_eV_A=fd,abs_error=abs(fd-analytic)))
    for i,j in pairs:
        if not (1<=i<=nq and 1<=j<=nq and i!=j):p.error('Invalid pair indices')
        i-=1;j-=1; xx=args[0][0];d=xx[j]-xx[i];r=d.norm().item()
        if r<1e-8:p.error('Overlapping pair in input')
        direction=d/r;center=(xx[i]+xx[j])/2;scan=[]
        for rr in sorted(set(a.distances+[r])):
            aa=[v.clone() for v in args];aa[0][0,i]=center-direction*rr/2;aa[0][0,j]=center+direction*rr/2
            try:
                out=evaluate(aa);g=out['qm_grad'][0];de=out['energy'].item()-e
                scan.append(dict(distance_A=rr,relative_eV=de,dE_dr_eV_A=((g[j]-g[i])*direction).sum().item()/2,max_qm_gradient_eV_A=g.norm(dim=-1).max().item()))
            except (ValueError,RuntimeError) as exc:scan.append(dict(distance_A=rr,error=str(exc)))
        report['pair_scans'].append(dict(pair=[i+1,j+1],atomic_numbers=[int(z[i]),int(z[j])],original_distance_A=r,scan=scan))
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='pair_scans'},indent=2));print('Scan data:',a.output)
    print('Scans hold all other coordinates fixed; they are OOD probes, not relaxed reaction profiles or a stability certificate.')

if __name__=='__main__':main()
