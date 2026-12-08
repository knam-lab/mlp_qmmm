"""Core: archive implementation."""
from __future__ import annotations

from mlp_qmmm.core.contracts import region_key
import json
import numpy as np


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def read_npz(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}


def unpack_saved(path):
    a=read_npz(path)
    packed='qm_ptr' in a or 'mm_ptr' in a
    if packed:
        ptr={r:np.asarray(a[r+'_ptr']) for r in ('qm','mm')}
        n=int(np.asarray(a['num_graphs']).item())
        for r,p in ptr.items():
            if p.dtype.kind not in 'iu' or p.shape!=(n+1,) or p[0]!=0 or p[-1]!=len(a[r+'_coords']) or np.any(p[1:]<p[:-1]) or (r=='qm' and np.any(p[1:]==p[:-1])):
                raise ValueError(f'Invalid {r}_ptr in saved dataset')
            if r+'_batch' in a and not np.array_equal(a[r+'_batch'],np.repeat(np.arange(n),np.diff(p))): raise ValueError(f'Invalid {r}_batch')
    else:
        if a['qm_coords'].ndim!=3: raise ValueError('Dense test_data.npz requires (B,Nq,3) coordinates')
        n=len(a['qm_coords']); ptr={}
    frames=[]
    for i in range(n):
        f={}
        for k,v in a.items():
            if k in ('num_graphs','qm_ptr','mm_ptr','qm_batch','mm_batch','__file__'): continue
            r=region_key(k)
            if packed and r:
                if len(v)!=ptr[r][-1]: raise ValueError(f'Misaligned packed field {k}')
                f[k]=v[ptr[r][i]:ptr[r][i+1]]
            else:
                if v.ndim==0 or len(v)!=n: raise ValueError(f'Misaligned frame field {k}')
                f[k]=v[i]
        frames.append(f)
    return frames,packed
