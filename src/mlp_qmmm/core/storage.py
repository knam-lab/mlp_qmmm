"""Bounded-memory canonical staging, with numeric NPZ records (never pickle)."""
from __future__ import annotations
from collections.abc import Sequence
import io
from pathlib import Path
import sqlite3
import numpy as np
from .normalization import apply_reference

class FrameStore(Sequence):
    def __init__(self, backend, directory, shard_frames=256):
        self.backend=backend; self.directory=Path(directory); self.shard_frames=shard_frames
        self.metadata=[]; self.records=[]; self.norm=None; self._writer=None; self._shard=-1
        if backend!='memory': self.directory.mkdir(parents=True,exist_ok=True)
    def append(self, f, meta):
        i=len(self.metadata)
        if self.backend=='memory': self.records.append(f)
        elif self.backend=='indexed':
            path=self.directory/f'{i:09d}.npz'; np.savez(path,**f); self.records.append(str(path))
        else:
            shard=i//self.shard_frames
            if shard!=self._shard:
                self.finish(); self._shard=shard
                path=self.directory/f'shard_{shard:06d}.sqlite'
                self._writer=sqlite3.connect(path)
                self._writer.execute('CREATE TABLE frames (id INTEGER PRIMARY KEY, payload BLOB NOT NULL)')
            b=io.BytesIO(); np.savez(b,**f)
            self._writer.execute('INSERT INTO frames VALUES (?,?)',(i,sqlite3.Binary(b.getvalue())))
            self.records.append((str(self.directory/f'shard_{shard:06d}.sqlite'),i))
        self.metadata.append(meta)
    def finish(self):
        if self._writer is not None:
            self._writer.commit(); self._writer.close(); self._writer=None
    def __len__(self): return len(self.metadata)
    def __getitem__(self,i):
        if isinstance(i,slice): return [self[j] for j in range(*i.indices(len(self)))]
        i=int(i); rec=self.records[i]
        if self.backend=='memory': f=dict(rec)
        elif self.backend=='indexed':
            with np.load(rec,allow_pickle=False) as z: f=dict(z)
        else:
            p,j=rec
            conn=sqlite3.connect(Path(p).resolve().as_uri()+'?mode=ro',uri=True)
            try: payload=conn.execute('SELECT payload FROM frames WHERE id=?',(j,)).fetchone()[0]
            finally: conn.close()
            with np.load(io.BytesIO(payload),allow_pickle=False) as z: f=dict(z)
        return apply_reference(f,self.norm) if self.norm is not None else f
