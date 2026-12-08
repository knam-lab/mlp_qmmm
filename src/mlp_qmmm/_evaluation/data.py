"""Evaluation: data implementation."""
from __future__ import annotations

from mlp_qmmm.a_parser import get_adapter
from mlp_qmmm.core.archive import unpack_saved
from mlp_qmmm.core.manifest import load_manifest, artifact_path
from mlp_qmmm.core.contracts import region_key, target_key
from mlp_qmmm.core.data import FrameDataset, canonical_frame
from mlp_qmmm.core.normalization import reference_for, text
from mlp_qmmm.core.multisystem import annotate
from pathlib import Path
import numpy as np


def raw_energy(f,mode):
    if mode.startswith('diff') and 'E_high' in f and 'E_low' in f: return float(np.asarray(f['E_high']).item())-float(np.asarray(f['E_low']).item())
    key='E_'+mode.split('_')[0]
    if key in f: return float(np.asarray(f[key]).item())
    return None


def get_frames(c,root,flex,norm,cfg):
    d=c['dataset']; mode=norm['mode']
    if d['source']=='saved':
        path=Path(d['path']) if d['path'] else artifact_path(root,load_manifest(root),'test_data','test_data.npz')
        if path is None or not path.is_file(): raise FileNotFoundError('Saved test data unavailable; use an external dataset or enable save_test_data during training')
        frames,packed=unpack_saved(path)
        if packed!=flex: raise ValueError('Saved test data layout differs from model layout')
    else:
        frames=[]
        sources=d.get('datasets') or [dict(name=d.get('system_id') or 'default',input=d['path'],**{k:d[k] for k in ('formal_charge','multiplicity') if d.get(k) is not None})]
        if norm.get('method') in ('system_mean','atomic_system') and not d.get('datasets') and not d.get('system_id'):
            raise ValueError('External evaluation with system offsets requires dataset.system_id or named datasets')
        for source in sources:
            kw=dict(d['adapter_kwargs']); overrides=source.get('adapter_kwargs',{})
            if 'input_units' in overrides:
                for k in ('energy_unit','gradient_unit','coordinate_unit'): kw.pop(k,None)
            kw.update(overrides); kw.setdefault('mm_charge_zero_eps',cfg.get('adapter_kwargs',{}).get('mm_charge_zero_eps',0.0)); kw.update(energy_mode=mode,energy_outlier=False,de_outlier=False,grad_outlier=False,compute_deltas=True,write_summary=False,save_numpy=False,exit_after_parse=False)
            adapter=source.get('adapter',d['adapter'])
            if adapter in ('numpy','numpy_folder'): kw.update(flex=flex); kw.setdefault('input_units',d['input_units']); kw.update(max_mm=None,max_qm=None) if flex else kw.setdefault('max_mm',5000)
            if 'method' in norm and adapter in ('numpy','numpy_folder'):
                from mlp_qmmm.a_input_types.numpy_folder import _expand_numpy_paths, iter_canonical_numpy_frames
                reader=iter_canonical_numpy_frames(_expand_numpy_paths(source['input']),**kw)
            else: reader=get_adapter('numpy_folder' if adapter=='numpy' else adapter)(source['input'],**kw)
            for f in reader:
                if 'method' in norm and int(np.asarray(f['N_mm']).item())==0:
                    for lev in ('high','low'):
                        if 'E_'+lev in f:
                            for name in ('mm_grad_'+lev,'mm_espgrad_'+lev): f.setdefault(name,np.zeros_like(f['mm_coords']))
                    if mode.startswith('diff'):
                        for name in ('mm_dgrad','mm_espgrad_d'): f.setdefault(name,np.zeros_like(f['mm_coords']))
                frames.append(annotate(f,source))
    frames=frames[:c['max_frames']] if c['max_frames'] is not None else frames
    if not frames: raise ValueError('No test frames found')
    out=[]
    for f in frames:
        # Legacy saved arrays may have stored flattened Cartesian gradients.
        for k,v in list(f.items()):
            if region_key(k) and 'grad' in k and np.asarray(v).ndim==1: f[k]=np.asarray(v).reshape(-1,3)
        f=canonical_frame(f,flex)
        e=raw_energy(f,mode)
        if e is not None:
            ref=reference_for(f,norm)
            if 'energy_reference_eV' in f and not np.isclose(float(np.asarray(f['energy_reference_eV']).item()),ref,rtol=0,atol=1e-8): raise ValueError('Saved per-frame energy reference disagrees with model normalization')
            f['energy_reference_eV']=np.array([ref],dtype=np.float64)
            normalized=(e-ref)/norm['scale_eV']
            if d['source']=='saved' and 'energy' in f and not np.isclose(float(np.asarray(f['energy']).item()),normalized,rtol=2e-4,atol=2e-4): raise ValueError('Saved energy labels disagree with normalization metadata')
            f['energy']=np.array([normalized],dtype=np.float64)
        elif d['source']=='external' or 'method' in norm: raise ValueError('Dataset requires raw reference energies for multisystem normalization')
        elif 'energy' not in f and 'dE' in f and mode.startswith('diff'): f['energy']=f['dE']
        if mode.startswith('diff') and 'energy' in f: f['dE']=f['energy']
        out.append(f)
    return out


def build_dataset(c,frames,io,cfg,flex,inputs,norm):
    species=io.get('species') or cfg.get('trainer',{}).get('species')
    if not species and c['dataset']['source']=='saved' and all('atom_types' in f for f in frames):
        zmap={}
        for f in frames:
            for z,t in zip(f['qm_Z'],f['atom_types']):
                z,t=int(z),int(t)
                if t in zmap and zmap[t]!=z: raise ValueError('Inconsistent saved species mapping')
                zmap[t]=z
        if sorted(zmap)==list(range(len(zmap))) and len(set(zmap.values()))==len(zmap): species=[zmap[i] for i in range(len(zmap))]
    if not species: raise ValueError('Missing trained species ordering; cannot infer from an external dataset')
    if len(set(species))!=len(species): raise ValueError('Invalid saved species ordering')
    for f in frames:
        if not set(map(int,f['qm_Z'])).issubset(species): raise ValueError('Test data contains species absent from trained mapping')
        if c['dataset']['source']=='saved' and 'atom_types' in f and not np.array_equal(f['atom_types'],[species.index(int(z)) for z in f['qm_Z']]): raise ValueError('Saved atom_types disagree with species mapping')
    keys=list(c['targets'] or io.get('loss_keys') or cfg.get('losses',{}))
    if not keys: raise ValueError('No evaluation targets selected')
    mode=norm['mode']; masks=io.get('masks',{})
    # Use actual reference gradients when present; derive only missing matching MM targets.
    if c['derive_mm_grad']:
        for k in list(keys):
            if 'espgrad' in k or k=='mm_esp_grad':
                dest='mm_grad' if k in ('mm_espgrad','mm_esp_grad') else 'mm_dgrad' if k=='mm_espgrad_d' else k.replace('espgrad','grad',1)
                if dest not in keys: keys.append(dest)
                src=target_key(k,mode); dst=target_key(dest,mode)
                for f in frames:
                    if dst not in f and src in f: f[dst]=f[src]*f['mm_Q'][:,None]
    for k in keys:
        tk=target_key(k,mode)
        if any(tk not in f for f in frames): raise ValueError(f'Missing reference target {tk} for {k}')
    dc={'losses':{k:{} for k in keys},'adapter_kwargs':{'energy_mode':mode},'masks':masks,'model':{'inputs':inputs}}
    return FrameDataset(frames,list(species),dc,flex),keys,masks,list(species)
