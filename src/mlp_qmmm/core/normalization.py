"""Coordinate-independent energy references; physical derivatives retain a single scale."""
from __future__ import annotations
from collections import Counter
import json
import numpy as np

METHODS = ('none','global_mean','system_mean','composition_mean','atomic_reference','atomic_reference_zscore','atomic_system')

def raw_energy(frame, mode):
    level = mode.split('_')[0]
    def value(k):
        a=np.asarray(frame[k], dtype=np.float64)
        if a.size!=1 or not np.isfinite(a).all(): raise ValueError(f'Invalid {k}')
        return float(a.item())
    return value('E_high')-value('E_low') if level=='diff' else value('E_'+level)

def text(frame, key, default=''):
    return str(np.asarray(frame.get(key,default)).item())

def composition(frame):
    return json.dumps([sorted(Counter(map(int,frame['qm_Z'])).items()),text(frame,'formal_charge'),text(frame,'multiplicity')],separators=(',',':'))

def system(frame):
    return text(frame,'system_id','default')

def counts(frame, species):
    c=Counter(map(int,frame['qm_Z']))
    if set(c)-set(species): raise ValueError(f'Unseen element(s) in energy reference: {sorted(set(c)-set(species))}')
    return np.array([c[z] for z in species], dtype=np.float64)

def reference_for(frame, norm):
    method=norm.get('method','legacy')
    ref=float(norm['reference_eV'])
    if method in ('system_mean','composition_mean'):
        key=system(frame) if method=='system_mean' else composition(frame)
        if key not in norm['offsets_eV']: raise ValueError(f'No fitted {method} reference for {key}; use an applicable atomic reference or supply a known system')
        ref+=norm['offsets_eV'][key]
    if method in ('atomic_reference','atomic_reference_zscore','atomic_system'):
        a=counts(frame,norm['species']); basis=np.asarray(norm['row_space'],dtype=np.float64)
        # Minimum-norm coefficients are identifiable only on the span of training compositions.
        if np.linalg.norm(a-(a@basis.T)@basis)>1e-8*max(1.,np.linalg.norm(a)):
            raise ValueError('QM composition lies outside the fitted atomic-reference row space; fit on more independent compositions')
        ref+=float(a@np.asarray(norm['atomic_eV']))
        if method=='atomic_system':
            key=system(frame)
            if key not in norm['offsets_eV']: raise ValueError(f'No fitted system residual offset for {key}')
            ref+=norm['offsets_eV'][key]
    return ref

def fit_reference(frames, indices, mode, options):
    fs=[frames[i] for i in indices]
    if not fs: raise ValueError('Cannot fit empty training reference')
    method=options.get('method','global_mean'); scale_method=options.get('scale','none')
    if method not in METHODS or scale_method not in ('none','std','mean_abs'): raise ValueError('Invalid energy normalization method/scale')
    if method=='atomic_reference_zscore': scale_method='std'
    e=np.array([raw_energy(f,mode) for f in fs],dtype=np.float64)
    norm=dict(mode=mode,method=method,scope='train',reference_eV=0.,scale_eV=1.,stats={},model_energy='(raw_energy_eV-reference_for(frame))/scale_eV',model_derivatives='normalized; multiply by scale_eV for physical derivatives')
    if method=='global_mean': norm['reference_eV']=float(e.mean())
    if method in ('atomic_reference','atomic_reference_zscore','atomic_system'):
        species=sorted({int(z) for f in fs for z in f['qm_Z']})
        A=np.stack([counts(f,species) for f in fs]); u,s,v=np.linalg.svd(A,full_matrices=False)
        rank=int(np.sum(s>max(A.shape)*np.finfo(float).eps*s[0]))
        coef=v[:rank].T@((u[:,:rank].T@e)/s[:rank])
        norm.update(species=species,atomic_eV=coef.tolist(),row_space=v[:rank].tolist(),rank=rank,rank_deficient=rank<len(species))
    if method in ('system_mean','composition_mean','atomic_system'):
        fn=composition if method=='composition_mean' else system
        residual=e.copy()
        if method=='atomic_system': residual-=A@coef
        groups={}
        for f,y in zip(fs,residual): groups.setdefault(fn(f),[]).append(y)
        norm['offsets_eV']={k:float(np.mean(v)) for k,v in groups.items()}
    residual=e-np.array([reference_for(f,norm) for f in fs])
    if scale_method=='std': norm['scale_eV']=max(float(residual.std()),1e-12)
    elif scale_method=='mean_abs': norm['scale_eV']=max(abs(float(e.mean())),1e-12)
    norm['stats']={'residual_mean_eV':float(residual.mean()),'residual_std_eV':float(residual.std()),'fit_frames':len(fs)}
    return norm

def apply_reference(frame, norm):
    f=dict(frame); ref=reference_for(f,norm)
    f['energy_reference_eV']=np.asarray([ref],dtype=np.float64)
    f['energy']=np.asarray([(raw_energy(f,norm['mode'])-ref)/norm['scale_eV']],dtype=np.float32)
    if norm['mode'].startswith('diff'): f['dE']=f['energy']
    return f

def normalization_signature(norm):
    return {k:norm[k] for k in ('mode','method','reference_eV','scale_eV','offsets_eV','species','atomic_eV','row_space') if k in norm}
