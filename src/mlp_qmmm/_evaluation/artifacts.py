"""Evaluation: artifacts implementation."""
from __future__ import annotations

from mlp_qmmm.a_input_types.utils import resolve_energy_mode
from mlp_qmmm.core.archive import read_json
from mlp_qmmm.core.normalization import normalization_signature
from mlp_qmmm.core.contracts import MODELS, STATIC_INPUTS
from mlp_qmmm.core.manifest import load_manifest, artifact_path
from pathlib import Path
import importlib
import math
import torch
import yaml


def load_run(c):
    root=Path(c['run_dir']).expanduser().resolve()
    manifest=load_manifest(root)
    io=read_json(artifact_path(root,manifest,'model_io','model_io.json'))
    if not io: raise FileNotFoundError(root/'model_io.json')
    cfg={}
    config_path=artifact_path(root,manifest,'config','config_used.yml')
    if not manifest and not config_path.is_file(): config_path=root/'config_used.yaml'
    if config_path and config_path.is_file(): cfg=yaml.safe_load(config_path.read_text())
    if manifest and not cfg: raise ValueError('Completed run is missing its resolved config')
    m=cfg.get('model',{}); tc=cfg.get('trainer',{})
    inputs=io.get('input_keys') or m.get('inputs') or list(STATIC_INPUTS)
    layout=io.get('layout') or ('packed' if 'qm_batch' in inputs else 'dense')
    if layout not in ('packed','dense'): raise ValueError(f'Unknown layout: {layout}')
    if manifest and layout!=manifest['layout']: raise ValueError('Run manifest and model_io layout disagree')
    flex=layout=='packed'
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if c['device']=='auto' else c['device'])
    if device.type=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA requested but not available')
    source=c['model_source']; file=c['model_file']
    # Never silently fall back to a different checkpoint in a manifest-backed run.
    paths = {name: artifact_path(root,manifest,name,legacy) for name,legacy in
             [('state_dict','model_state.pt'),('torchscript','model_script.pt'),('best_checkpoint','ckpt.pt')]}
    if not manifest:
        paths['best_checkpoint']=next((root/x for x in ('ckpt.pt','best.pt','checkpoint.pt','last.pt') if (root/x).is_file()),root/'ckpt.pt')
    if source=='auto':
        source=next((name for name in ('state_dict','torchscript','checkpoint')
                     if (name!='state_dict' or cfg) and paths['best_checkpoint' if name=='checkpoint' else name] is not None
                     and paths['best_checkpoint' if name=='checkpoint' else name].is_file()),None)
        if source is None: raise FileNotFoundError('No usable model artifact in training run')
    if file: path=Path(file); path=path if path.is_absolute() else root/path
    else: path=paths['best_checkpoint' if source=='checkpoint' else source]
    if path is None or not path.is_file(): raise FileNotFoundError(f'Model artifact unavailable: {source} ({path})')
    ckpt={}
    if source=='torchscript':
        model=torch.jit.load(str(path),map_location=device)
        if getattr(model,'physical_md_export',False):
            raise ValueError('model_md.pt is already in physical units; use model_script.pt for normalized evaluation to avoid double scaling')
    else:
        obj=torch.load(path,map_location='cpu',weights_only=True)
        if source=='checkpoint':
            ckpt=obj; state=ckpt['model_state']
            ck_cfg=ckpt.get('cfg') or cfg
            if cfg and ck_cfg.get('model')!=cfg.get('model'):
                raise ValueError('Checkpoint model configuration differs from run configuration')
            ck_species=ck_cfg.get('trainer',{}).get('species')
            if ck_species is not None and io.get('species') is not None and ck_species!=io['species']:
                raise ValueError('Checkpoint species mapping differs from run metadata')
            cfg=ck_cfg
            m=cfg.get('model',{}); tc=cfg.get('trainer',{})
        else: state=obj
        if not m: raise ValueError('State dictionary requires saved model configuration')
        from mlp_qmmm.core.contracts import migrate_model
        migrate_model(m)
        arch=m.get('architecture'); builtin=MODELS.get(arch) or next((v for v in MODELS.values() if v[1]==m.get('class')),None)
        if builtin:
            mod,cls,packed=builtin
            if packed!=flex: raise ValueError('Model architecture conflicts with model_io layout')
            module='mlp_qmmm.b_nn_types.'+mod
            if m.get('class',cls)!=cls: raise ValueError('Conflicting model class')
        elif c['allow_custom_model']: module,cls=m['module'],m['class']
        else: raise ValueError('Unknown architecture; custom imports require allow_custom_model=true')
        model=getattr(importlib.import_module(module),cls)(cfg)
        model.load_state_dict(state,strict=True); model.to(device)
    model.eval()
    norm_path=artifact_path(root,manifest,'normalization','energy_normalization.json')
    disk_norm=read_json(norm_path) if norm_path else {}
    sources=[n for n in (c['normalization'],ckpt.get('energy_normalization'),disk_norm,io.get('energy_normalization')) if n]
    if sources and any(normalization_signature(n) != normalization_signature(sources[0]) for n in sources[1:]):
        raise ValueError('Energy normalization sources disagree; check model and run metadata')
    if manifest and not disk_norm: raise ValueError('Completed run is missing its normalization metadata')
    norm=sources[0] if sources else None
    mode=(norm or {}).get('mode') or cfg.get('adapter_kwargs',{}).get('energy_mode')
    if not mode and cfg: mode=resolve_energy_mode(None,bool(cfg.get('adapter_kwargs',{}).get('demean',True)))
    if not mode: raise ValueError('Energy mode missing; provide normalization.mode, reference_eV and scale_eV explicitly')
    mode=resolve_energy_mode(mode,False)
    if not norm:
        if mode in ('diff','high','low'): norm=dict(mode=mode,reference_eV=0.,scale_eV=1.,scope='legacy_raw')
        else: raise ValueError('Legacy normalized run lacks normalization metadata. Supply its original reference_eV and scale_eV; do not fit them on test data.')
    ref=float(norm['reference_eV']); scale=float(norm['scale_eV'])
    if not math.isfinite(ref) or not math.isfinite(scale) or scale<=0: raise ValueError('Invalid energy normalization')
    norm={**norm,'mode':mode,'reference_eV':ref,'scale_eV':scale}
    return root,io,cfg,model,device,flex,inputs,norm,path,source
