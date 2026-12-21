"""Epoch-boundary continuation and weight-only initialization."""
from __future__ import annotations
import csv
import hashlib
import random
from pathlib import Path
import numpy as np
import torch

# Changes that do not change the training objective or sampling.
REPORT_KEYS = {'source_format','out_dir','save_path','progress_txt','device','epochs','overwrite',
               'resume_from','pretrained_from','print_every','print_units','print_detail',
               'print_keys','progress_every','live_progress','save_progress','save_last',
               'save_script_every','export_script','save_test_data','test_rot_eval'}


def read_checkpoint(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not {'model_state','cfg','energy_normalization'} <= state.keys():
        raise ValueError('Use a full training checkpoint (ckpt.pt, best.pt or last.pt), not model_state.pt or TorchScript')
    from mlp_qmmm.core.contracts import migrate_model
    migrate_model(state['cfg']['model'])
    return state


def fingerprint(frames):
    """Hash the exact parsed numeric arrays, in adapter-kept order."""
    h = hashlib.sha256()
    for f in frames:
        h.update(b'frame\0')
        for k in sorted(f):
            a = np.asarray(f[k])
            if a.dtype.kind not in 'biuf':
                continue
            a = np.ascontiguousarray(a)
            h.update(repr((k,a.dtype.str,a.shape)).encode() + b'\0')
            h.update(memoryview(a.reshape(-1)).cast('B'))
    return h.hexdigest()


def capture_rng(loaders, device):
    n = np.random.get_state()
    return {'python':random.getstate(), 'numpy':(n[0],n[1].tolist(),n[2],n[3],n[4]),
            'torch':torch.get_rng_state(), 'cuda':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
            'loaders':{k:v.generator.get_state() for k,v in loaders.items()},
            'samplers':{k:v.batch_sampler.rng.getstate() for k,v in loaders.items() if hasattr(v.batch_sampler,'rng')}}


def restore_rng(state, loaders, device):
    random.setstate(state['python'])
    n=state['numpy']; np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(state['torch'].cpu())
    if device.type=='cuda' and state['cuda']:
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device count changed; use pretrained_from for a different GPU topology')
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])
    for k,v in loaders.items():
        v.generator.set_state(state['loaders'][k].cpu())
        if k in state['samplers']:
            v.batch_sampler.rng.setstate(state['samplers'][k])


def validate_resume(cfg, old, flex):
    from .config import resolve_config
    prev=resolve_config(old['cfg'],flex)
    for k in set(prev)|set(cfg):
        if k=='trainer': continue
        if prev.get(k)!=cfg.get(k):
            raise ValueError(f'Resume requires unchanged {k}; use pretrained_from to change training setup')
    for k in (set(prev['trainer'])|set(cfg['trainer']))-REPORT_KEYS:
        if prev['trainer'].get(k)!=cfg['trainer'].get(k):
            raise ValueError(f'Resume requires unchanged trainer.{k}')
    if list(prev['losses']) != list(cfg['losses']):
        raise ValueError('Resume requires unchanged loss ordering')
    if cfg['optim']['schedule'] in ('onecycle','warmup_cosine') and cfg['trainer']['epochs']!=prev['trainer']['epochs']:
        raise ValueError('Fixed-duration schedule resume requires the original total epochs; use pretrained_from for a new schedule')
    if int(cfg['trainer']['epochs'])<=int(old['epoch']):
        raise ValueError('trainer.epochs must exceed the checkpoint epoch (total epochs, not additional epochs)')


def find_best(source, state):
    """Preserve earlier best model when continuing from last.pt."""
    meta=state.get('continuation',{})
    if meta.get('best_epoch')==state['epoch'] or source.name!='last.pt' and not meta:
        return state
    old_path=Path(state['cfg']['trainer']['save_path'])
    candidates=[source.parent/old_path.name,old_path]
    for p in candidates:
        if p.is_file() and p.resolve()!=source.resolve():
            best=read_checkpoint(p)
            if best['epoch']<=state['epoch'] and best['split_indices']==state['split_indices'] and best['energy_normalization']==state['energy_normalization'] and best['cfg']==state['cfg'] and (not meta or best['epoch']==meta['best_epoch']):
                return best
    raise ValueError('Cannot locate the matching earlier best checkpoint; keep last.pt and original best checkpoint together')


def copy_history(source, dest, epoch):
    path=source.parent/'logs'/'train_val_metrics.csv'
    if not path.is_file(): return False
    with path.open(newline='') as f:
        rows=csv.reader(f); header=next(rows,None)
        with dest.open(newline='') as out:
            expected=next(csv.reader(out),None)
        if header!=expected: raise ValueError('Checkpoint metrics CSV header does not match current losses')
        with dest.open('a',newline='') as out:
            w=csv.writer(out)
            for row in rows:
                if len(row)==len(header) and int(row[0])<=epoch: w.writerow(row)
    return True
