"""Export canonical physical frames without creating a model or reserving a GPU."""
from pathlib import Path
import numpy as np
from mlp_qmmm.core.artifacts import write_json
from mlp_qmmm.core.normalization import system


def export(frames, meta, split, cfg, directory, fingerprint, log):
    dest=directory/'clean'
    dest.mkdir(exist_ok=False)
    kept=sorted(i for group in split.values() for i in group)
    groups={}
    rows=[]
    for i in kept:
        f=frames[i]
        name=system(meta[i]) if 'system_id' in meta[i] else 'default'
        group=groups.setdefault(name,'system_%03d'%len(groups))
        folder=dest/group
        folder.mkdir(exist_ok=True)
        file=folder/f'{i:09d}.npz'
        labels={k:np.asarray(v) for k,v in f.items() if k.startswith(('qm_','mm_','N_','E_')) or k in
                ('md_step','time_ps','source_method','model_id','system_id','trajectory_id','frame_id','window_id','formal_charge','multiplicity')}
        labels={k:v for k,v in labels.items() if k not in ('qm_dgrad','mm_dgrad','mm_espgrad_d') and not v.dtype.hasobject}
        np.savez(file,**labels)
        rows.append(dict(index=i,file=str(file.relative_to(dest)),source=str(f.get('__file__','')),system=name))
        if len(rows)%100==0 or len(rows)==len(kept):
            log(f'Exported {len(rows)}/{len(kept)} frames')
    write_json(dest/'manifest.json',dict(frames=rows,source_sha256=fingerprint,groups=groups,
               units=dict(energy_unit='ev',gradient_unit='ev/angstrom',coordinate_unit='angstrom',input_gradient_type='gradient'),
               source_split=split))
    log('Cleanup complete. Reuse physical labels with eV, angstrom and gradient convention.')
