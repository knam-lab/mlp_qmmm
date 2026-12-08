"""Core: artifacts implementation."""
from __future__ import annotations

from mlp_qmmm.core.contracts import region_key
from pathlib import Path
from typing import Callable
from typing import Sequence
import json
import math
import numpy as np
import os
import tempfile
import torch
import yaml


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [_json_safe(v) for v in value]
    if isinstance(value,(float,np.floating)) and not math.isfinite(value):
        return None
    if isinstance(value,np.generic):
        return value.item()
    return value


def atomic_bytes(path: Path, writer: Callable):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="."+path.name+".", dir=path.parent)
    os.close(fd)
    try:
        writer(tmp)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path: Path, value: dict):
    atomic_bytes(path, lambda p: Path(p).write_text(json.dumps(_json_safe(value),indent=2,allow_nan=False)+"\n",encoding="utf-8"))


def write_yaml(path: Path, value: dict):
    atomic_bytes(path, lambda p: Path(p).write_text(yaml.safe_dump(value,sort_keys=False),encoding="utf-8"))


def save_torch(path: Path, value):
    atomic_bytes(path, lambda p: torch.save(value,p))


def export_test_data(path: Path, frames: Sequence[dict], flex: bool):
    """Numeric NPZ only. Legacy dense layout, or packed layout with graph pointers."""
    if not frames:
        return
    keys = set.intersection(*(set(f) for f in frames)) - {"__file__"}
    out = {}
    lengths = {r: [len(f[r+"_coords"]) for f in frames] for r in ("qm","mm")}
    for k in sorted(keys):
        arrays = [np.asarray(f[k]) for f in frames]
        if k in ("system_id","trajectory_id","window_id","frame_id","formal_charge","multiplicity") and all(a.dtype.kind in "US" for a in arrays):
            out[k]=np.stack(arrays)
            continue
        if any(a.dtype.kind not in "fiub" for a in arrays):
            continue
        r = region_key(k)
        if flex and r:
            out[k] = np.concatenate(arrays,axis=0)
        elif not flex and r == "mm":
            n = max(lengths[r])
            out[k] = np.stack([np.pad(a,[(0,n-len(a))]+[(0,0)]*(a.ndim-1)) for a in arrays])
        else:
            out[k] = np.stack(arrays)
    if flex:
        for r in ("qm","mm"):
            out[r+"_batch"] = np.repeat(np.arange(len(frames)),lengths[r]).astype(np.int64)
            out[r+"_ptr"] = np.r_[0,np.cumsum(lengths[r])].astype(np.int64)
        out["num_graphs"] = np.asarray(len(frames), dtype=np.int64)
    def writer(p):
        with open(p,"wb") as f:
            np.savez_compressed(f,**out)
    atomic_bytes(path, writer)


def export_test_data_streaming(path: Path, frames: Sequence[dict], indices: Sequence[int], flex: bool):
    """Write the same NPZ contract using disk-backed NPY members; no all-frame RAM stack.

    Two sequential passes over retained frames establish the schema and then fill
    the member files. The compressed archive is written atomically.
    """
    import zipfile
    if not indices: return
    keys=None; shape_info={}; lengths={'qm':[],'mm':[]}
    strings={'system_id','trajectory_id','window_id','frame_id','formal_charge','multiplicity'}
    for i in indices:
        f=frames[i]
        valid={k for k,v in f.items() if np.asarray(v).dtype.kind in 'fiub' or (k in strings and np.asarray(v).dtype.kind in 'US')}
        keys=valid if keys is None else keys&valid
        for r in lengths: lengths[r].append(len(f[r+'_coords']))
        for k in keys:
            a=np.asarray(f[k]); r=region_key(k); tail=a.shape[1:] if r else a.shape
            if k not in shape_info: shape_info[k]=(tail,a.dtype)
            else:
                old_tail,old_dtype=shape_info[k]
                if tail!=old_tail: raise ValueError(f'Inconsistent archive field shape {k}')
                shape_info[k]=(tail,np.result_type(old_dtype,a.dtype))
    ptr={r:np.r_[0,np.cumsum(v)].astype(np.int64) for r,v in lengths.items()}
    # Scratch disk is colocated with the canonical stage cache, not the output filesystem.
    with tempfile.TemporaryDirectory(prefix='test-export-',dir=getattr(frames,'directory',None)) as tmp:
        root=Path(tmp); maps={}
        for k in sorted(keys):
            r=region_key(k); tail,dtype=shape_info[k]
            shape=(int(ptr[r][-1]),*tail) if r and flex else (len(indices),max(lengths[r]),*tail) if r else (len(indices),*tail)
            maps[k]=np.lib.format.open_memmap(root/(k+'.npy'),mode='w+',dtype=dtype,shape=shape)
        for j,i in enumerate(indices):
            f=frames[i]
            for k,m in maps.items():
                r=region_key(k)
                if r and flex: m[ptr[r][j]:ptr[r][j+1]]=f[k]
                elif r: m[j,:len(f[k])]=f[k]
                else: m[j]=f[k]
        for m in maps.values(): m.flush()
        maps.clear(); del m
        if flex:
            for r in lengths:
                np.save(root/(r+'_ptr.npy'),ptr[r],allow_pickle=False)
                # Build assignment array in place, avoiding a large temporary repeat.
                a=np.lib.format.open_memmap(root/(r+'_batch.npy'),mode='w+',dtype=np.int64,shape=(int(ptr[r][-1]),))
                for j in range(len(indices)): a[ptr[r][j]:ptr[r][j+1]]=j
                a.flush();del a
            np.save(root/'num_graphs.npy',np.array(len(indices),dtype=np.int64),allow_pickle=False)
        def writer(p):
            with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as z:
                for member in sorted(root.glob('*.npy')): z.write(member,member.name)
        atomic_bytes(path,writer)
