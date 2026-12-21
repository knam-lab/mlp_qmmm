"""Named datasets, train-fitted filtering and deterministic grouped splitting."""
from __future__ import annotations
from collections import defaultdict, Counter
import hashlib
import math
from pathlib import Path
import re
import numpy as np
from .normalization import METHODS, composition, system, text, raw_energy, fit_reference, reference_for
from .storage import FrameStore
from .data import canonical_frame
from .contracts import target_key
from mlp_qmmm.a_input_types.utils import collect_gradient_scores

NEW_KEYS=('datasets','energy_normalization','outlier_detection','split','sampling','storage')
def enabled(cfg): return any(k in cfg for k in NEW_KEYS)

def validate_options(cfg, flex):
    if not enabled(cfg): return
    if cfg['adapter'] not in ('numpy','numpy_folder'): raise ValueError('Multisystem data currently require the NumPy adapter')
    from mlp_qmmm.core.schema import schema
    from jsonschema import Draft202012Validator
    specs=schema('trainer')['properties']
    for key in NEW_KEYS:
        if key in cfg:
            errors=list(Draft202012Validator(specs[key]).iter_errors(cfg[key]))
            if errors: raise ValueError(f'{key}: {errors[0].message}')
    if cfg['trainer']['energy_stats_scope']!='train': raise ValueError('Multisystem preprocessing fits training data only')
    entries=cfg.get('datasets')
    if entries is None: entries=[dict(name='default',input=cfg['input'])]
    if not isinstance(entries,list) or not entries: raise ValueError('datasets must be a nonempty list')
    names=set()
    for d in entries:
        if not isinstance(d,dict) or not isinstance(d.get('name'),str) or not d['name'].strip() or not d.get('input'): raise ValueError('Each dataset requires a name and input')
        if d['name'] in names: raise ValueError('Dataset names must be unique')
        names.add(d['name'])
        if d.get('adapter',cfg['adapter']) not in ('numpy','numpy_folder'): raise ValueError('Named multisystem pipeline currently supports NumPy adapters only')
        if not isinstance(d.get('adapter_kwargs',{}),dict): raise ValueError('Dataset adapter_kwargs must be a mapping')
        if 'energy_mode' in d.get('adapter_kwargs',{}) and d['adapter_kwargs']['energy_mode']!=cfg['adapter_kwargs']['energy_mode']: raise ValueError('All datasets must have the same energy target mode')
        if any(d.get('adapter_kwargs',{}).get(k) for k in ('energy_outlier','de_outlier','grad_outlier','save_numpy','exit_after_parse')): raise ValueError('Use shared outlier_detection; adapter filtering/export disabled in named datasets')
        for key in ('trajectory_regex','window_regex','frame_regex'):
            if key in d and re.compile(d[key]).groups!=1: raise ValueError(f'{key} must contain exactly one capture group')
        for k in ('formal_charge','multiplicity'):
            if k in d and (not isinstance(d[k],int) or isinstance(d[k],bool) or (k=='multiplicity' and d[k]<1)): raise ValueError(f'Invalid {k}')
        if not math.isfinite(float(d.get('weight',1))) or float(d.get('weight',1))<=0: raise ValueError('Dataset weight must be positive')
    norm=cfg.get('energy_normalization',{})
    if norm.get('method','atomic_reference' if cfg.get('datasets') else 'global_mean') not in METHODS or norm.get('scale','none') not in ('none','std','mean_abs'): raise ValueError('Invalid energy_normalization')
    o=cfg.get('outlier_detection',{})
    if o.get('group_by','system_id') not in ('system_id','composition','global','atomic_residual'): raise ValueError('Invalid outlier group_by')
    if o.get('apply_to','train') not in ('train','all'): raise ValueError('Invalid outlier apply_to')
    for v in [o.get('energy_fence_k',3.5),o.get('gradient',{}).get('fence_k',3.5)]:
        if not math.isfinite(float(v)) or float(v)<0: raise ValueError('Invalid outlier fence')
    if int(o.get('min_group_frames',8))<1: raise ValueError('min_group_frames must be positive')
    s=cfg.get('split',{})
    if s.get('strategy','stratified_system' if cfg.get('datasets') else 'random') not in ('random','stratified_system','grouped_trajectory','grouped_window','leave_one_system_out'): raise ValueError('Invalid split strategy')
    if s.get('strategy')=='leave_one_system_out' and (not s.get('test_systems') or not set(s['test_systems'])<=names or set(s['test_systems'])==names): raise ValueError('Specify existing test_systems, leaving at least one training system')
    sam=cfg.get('sampling',{})
    if sam.get('strategy','uniform_frames') not in ('uniform_frames','uniform_systems','sqrt_proportional','weighted'): raise ValueError('Invalid sampling strategy')
    if sam.get('epoch_size') is not None and int(sam['epoch_size'])<1: raise ValueError('epoch_size must be positive')
    storage=cfg.get('storage',{})
    if storage.get('backend','memory') not in ('memory','indexed','sharded'): raise ValueError('Invalid storage backend')
    if min(int(storage.get('chunk_frames',128)),int(storage.get('shard_frames',256)))<1: raise ValueError('Storage chunk/shard sizes must be positive')
    # All explicit options are recorded, including defaults, without altering old configs.
    mode=cfg['adapter_kwargs']['energy_mode']
    if cfg.get('datasets'):
        default_norm={'method':'atomic_reference','scale':'none'}
    else:
        default_norm={'method':'global_mean' if mode.endswith(('demean','zscore')) else 'none','scale':'std' if mode.endswith('zscore') else 'mean_abs' if mode.endswith('divmean') else 'none'}
    defaults={'energy_normalization':default_norm,'outlier_detection':{'enabled':False},'split':{'strategy':'stratified_system' if cfg.get('datasets') else 'random'},'sampling':{'strategy':'uniform_frames'},'storage':{'backend':'memory'}}
    for key,val in defaults.items(): cfg[key]={**val,**cfg.get(key,{})}
    if (cfg['adapter_kwargs'].get('energy_outlier') or cfg['adapter_kwargs'].get('de_outlier') or cfg['adapter_kwargs'].get('grad_outlier')):
        # Legacy keys are not used here. Fail rather than silently ignore an explicit request.
        raise ValueError('Disable legacy adapter outlier flags; use outlier_detection for multisystem data')

def entries(cfg):
    return cfg.get('datasets') or [dict(name='default',input=cfg['input'])]

def annotate(f,d):
    f=dict(f); f['system_id']=np.asarray(d['name'])
    path=text(f,'__file__')
    for key in ('trajectory','window','frame'):
        if key+'_regex' in d:
            match=re.search(d[key+'_regex'],path)
            if match is None: raise ValueError(f'{key}_regex does not match {path}')
            f[key+'_id']=np.asarray(match.group(1))
        else: f[key+'_id']=np.asarray(str(d.get(key+'_id',text(f,key+'_id'))))
    for k in ('formal_charge','multiplicity'):
        f[k]=np.asarray(str(d.get(k,text(f,k))))
    return f

def reader_kwargs(cfg,d,flex):
    kw=dict(cfg['adapter_kwargs']); overrides=d.get('adapter_kwargs',{})
    # An explicit per-source legacy convention should replace inherited individual units.
    if 'input_units' in overrides:
        for key in ('energy_unit','gradient_unit','coordinate_unit'): kw.pop(key,None)
    kw.update(overrides)
    kw.update(flex=flex,energy_outlier=False,de_outlier=False,grad_outlier=False,write_summary=False,save_numpy=False,exit_after_parse=False,compute_deltas=True)
    if flex: kw.update(max_qm=kw.get('max_qm'),max_mm=kw.get('max_mm'))
    return kw

def load_frames(cfg,flex,directory,log):
    from mlp_qmmm.a_input_types.numpy_folder import _expand_numpy_paths, resolve_input_units, iter_canonical_numpy_frames
    from mlp_qmmm._training.restart import fingerprint
    o=cfg['storage']; backend=o.get('backend','memory'); chunk=int(o.get('chunk_frames',128))
    store=FrameStore(backend,directory,int(o.get('shard_frames',256))); seen=set(); h=hashlib.sha256(); static_z=None
    gopt=cfg['outlier_detection'].get('gradient',{}); grad_keys=gopt.get('keys'); filter_grad=cfg['outlier_detection'].get('enabled',False) and gopt.get('enabled',False)
    if grad_keys is None: grad_keys=[target_key(k,cfg['adapter_kwargs']['energy_mode']) for k in cfg['losses'] if 'grad' in k]
    grad_keys=list(dict.fromkeys(grad_keys)); mode=cfg['adapter_kwargs']['energy_mode']; level=mode.split('_')[0]
    try:
        for d in entries(cfg):
            kw=reader_kwargs(cfg,d,flex); files=_expand_numpy_paths(d['input'])
            units=resolve_input_units(kw.get('input_units','ev'),**{k:kw[k] for k in ('energy_unit','gradient_unit','coordinate_unit','input_gradient_type') if k in kw})
            log(f"Dataset {d['name']}: {len(files)} files | {units}")
            for pos,f in enumerate(iter_canonical_numpy_frames(files,chunk_frames=chunk,**kw),1):
                if pos==1 or pos==len(files) or pos%max(1,kw.get('progress_every',50))==0:
                    log(f"Loaded {d['name']} {pos}/{len(files)}")
                f=annotate(canonical_frame(f,flex),d)
                p=str(Path(text(f,'__file__')).resolve())
                if p in seen: raise ValueError(f'Duplicate input file across datasets: {p}')
                seen.add(p)
                if not flex:
                    if static_z is None: static_z=f['qm_Z'].copy()
                    elif not np.array_equal(static_z,f['qm_Z']): raise ValueError('Static multisystem training requires identical QM species ordering')
                if int(f['N_mm'].item())==0:
                    for lev in ('high','low'):
                        if 'E_'+lev in f:
                            for name in ('mm_grad_'+lev,'mm_espgrad_'+lev):
                                f.setdefault(name,np.zeros_like(f['mm_coords']))
                    if level=='diff':
                        for name in ('mm_dgrad','mm_espgrad_d'): f.setdefault(name,np.zeros_like(f['mm_coords']))
                meta={k:f[k] for k in ('qm_Z','E_high','E_low','system_id','formal_charge','multiplicity','trajectory_id','window_id','frame_id','__file__') if k in f}
                meta.update(nq=len(f['qm_coords']),nm=len(f['mm_coords']))
                if filter_grad:
                    meta['gradient_scores']={k:float(collect_gradient_scores([f],k,gopt.get('metric','max_l2'))[0]) for k in grad_keys}
                # Validate requested supervision before any training.
                for k in cfg['losses']:
                    key=target_key(k,mode)
                    if key=='energy': continue
                    if key not in f: raise ValueError(f'{p}: missing target {key}')
                    region='qm' if key.startswith('qm_') else 'mm' if key.startswith('mm_') else None
                    a=np.asarray(f[key]); active=f[region+'_type']>0 if region else slice(None)
                    if not np.isfinite(a[active]).all(): raise ValueError(f'{p}: nonfinite active target {key}')
                raw_energy(meta,mode)
                h.update(fingerprint([f]).encode()); h.update(repr([(k,text(meta,k)) for k in ('system_id','formal_charge','multiplicity','trajectory_id','window_id','frame_id','__file__') if k in meta]).encode())
                store.append(f,meta)
        if not len(store): raise ValueError('Empty dataset')
    finally: store.finish()
    return store,h.hexdigest()

def make_split(meta,cfg):
    from mlp_qmmm._training.config import split_indices
    t=cfg['trainer']; val=float(t['val_fraction']); test=float(t['test_fraction']); seed=int(t['seed']); rng=np.random.default_rng(seed)
    opt=cfg['split']; strategy=opt.get('strategy','random')
    if strategy=='random': return split_indices(len(meta),val,test,seed)
    groups=defaultdict(list)
    for i,f in enumerate(meta): groups[system(f)].append(i)
    result={k:[] for k in ('train','val','test')}
    if strategy=='leave_one_system_out':
        held=set(opt['test_systems']); rest=[]
        for k,idx in groups.items():
            if k in held: result['test']+=idx
            else: rest+=idx
        local=split_indices(len(rest),val,0,seed)
        for k in ('train','val'): result[k]=[rest[i] for i in local[k]]
    elif strategy=='stratified_system':
        for i,(k,idx) in enumerate(sorted(groups.items())):
            try: local=split_indices(len(idx),val,test,seed+i)
            except ValueError as exc: raise ValueError(f'System {k} too small for stratification') from exc
            for name,ids in local.items(): result[name]+=[idx[j] for j in ids]
    else:
        field='trajectory_id' if strategy=='grouped_trajectory' else 'window_id'
        for k,idx in sorted(groups.items()):
            blocks=defaultdict(list)
            for i in idx:
                if not text(meta[i],field): raise ValueError(f'{strategy} requires {field} for every frame')
                blocks[text(meta[i],field)].append(i)
            keys=sorted(blocks); rng.shuffle(keys)
            n_req=3 if test else 2
            if len(keys)<n_req: raise ValueError(f'{k}: need at least {n_req} distinct {field} groups')
            # Greedily fill requested held-out frame counts, preserving at least one train group.
            for name,fraction,reserve in [('test',test,2),('val',val,1)]:
                if not fraction: continue
                target=len(idx)*fraction; count=0
                while len(keys)>reserve and (count<target or count==0):
                    block=blocks[keys.pop()]; result[name]+=block; count+=len(block)
            for key in keys: result['train']+=blocks[key]
    for k in result: rng.shuffle(result[k])
    return result

def filter_split(meta,split,cfg):
    opt=cfg['outlier_detection']; mode=cfg['adapter_kwargs']['energy_mode']
    report={'enabled':bool(opt.get('enabled',False)),'thresholds':{},'excluded':[],'unfitted_groups':[]}
    if not report['enabled']: return split,report
    group=opt.get('group_by','system_id'); grad=opt.get('gradient',{}); min_n=int(opt.get('min_group_frames',8))
    fn=system if group=='system_id' else composition if group=='composition' else lambda f:'global'
    pre=fit_reference(meta,split['train'],mode,{'method':'atomic_reference'}) if group=='atomic_residual' else None
    def values(f):
        v={}
        if opt.get('energy',True): v['energy']=raw_energy(f,mode)-(reference_for(f,pre) if pre else 0.)
        if opt.get("delta",False):
            v["delta"]=raw_energy(f,"diff")
        if grad.get('enabled',False): v.update(f['gradient_scores'])
        return v
    groups=defaultdict(list)
    for i in split['train']: groups[fn(meta[i])].append(i)
    for key,idx in groups.items():
        if len(idx)<min_n: report['unfitted_groups'].append(key); continue
        vals=[values(meta[i]) for i in idx]; thresholds={}
        for name in vals[0]:
            a=np.array([v[name] for v in vals]); q1,q3=np.quantile(a,[.25,.75]); k=float(opt.get('energy_fence_k',3.5) if name in ('energy','delta') else grad.get('fence_k',3.5))
            if not np.isfinite(a).all(): raise ValueError(f'Nonfinite filter score {name}')
            # Constant scores do not provide a meaningful fence.
            if q3==q1: continue
            thresholds[name]=[float(q1-k*(q3-q1)),float(q3+k*(q3-q1))]
        report['thresholds'][key]=thresholds
    out={k:[] for k in split}
    for name,idx in split.items():
        for i in idx:
            key=fn(meta[i]); threshold=report['thresholds'].get(key,{})
            if key not in report['thresholds'] and key not in report['unfitted_groups']: report['unfitted_groups'].append(key)
            reasons=[]
            if threshold and (name=='train' or opt.get('apply_to','train')=='all'):
                # Unseen atomic compositions cannot be filtered by an inapplicable baseline.
                try: vals=values(meta[i])
                except ValueError:
                    if name=='train': raise
                    vals={}
                reasons=[k for k,(lo,hi) in threshold.items() if k in vals and not lo<=vals[k]<=hi]
            if reasons: report['excluded'].append({'index':i,'split':name,'file':text(meta[i],'__file__'),'system':system(meta[i]),'reasons':reasons})
            else: out[name].append(i)
        if idx and not out[name]: raise ValueError(f'Filtering removed every {name} frame')
    for key,idx in groups.items():
        if not any(system(meta[i])==system(meta[idx[0]]) for i in out['train']) and group=='system_id': raise ValueError(f'Filtering removed all training frames for {key}')
    return out,report

def manifest(meta,split):
    assignment={i:k for k,idx in split.items() for i in idx}
    rows=[]
    for i,f in enumerate(meta):
        rows.append(dict(index=i,source_file=text(f,'__file__'),system_id=system(f),composition=composition(f),n_qm=f['nq'],n_mm=f['nm'],split=assignment.get(i,'excluded'),**{k+'_eV':float(np.asarray(f[k]).item()) for k in ('E_high','E_low') if k in f},**{k:text(f,k) for k in ('trajectory_id','window_id','frame_id','formal_charge','multiplicity') if k in f}))
    return rows
