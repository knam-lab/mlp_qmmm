"""Evaluation: reporting implementation."""
from __future__ import annotations

import csv
import math
import numpy as np


def metrics(p,t):
    if not len(p): return dict(N=0,MAE=None,RMSE=None,R2=None,bias=None)
    err=p-t; var=np.sum((t-t.mean())**2)
    return dict(N=int(len(p)),MAE=float(np.mean(abs(err))),RMSE=float(np.sqrt(np.mean(err**2))),R2=float(1-np.sum(err**2)/var) if var>0 else None,bias=float(err.mean()))


def representations(p,t,m,vector,mode):
    if vector:
        if mode in ('both','component'): yield 'component',p[m],t[m]
        if mode in ('both','magnitude'):
            valid=m.all(axis=-1); yield 'magnitude',np.linalg.norm(p[valid],axis=-1),np.linalg.norm(t[valid],axis=-1)
    else: yield 'scalar',p[m],t[m]


def csv_write(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def plots(out,name,p,t,label,stat,c,rng):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    opts=c['plots']; n=min(len(p),opts['max_points']); ix=rng.choice(len(p),n,replace=False) if n<len(p) else slice(None)
    p,t=p[ix],t[ix]; lo=min(p.min(),t.min()); hi=max(p.max(),t.max()); pad=max((hi-lo)*.04,1e-8); lo-=pad; hi+=pad
    for kind in ('parity','density','residual'):
        if not opts[kind]:continue
        fig,ax=plt.subplots(figsize=(5.5,4.8))
        if kind=='parity': ax.scatter(t,p,s=4,alpha=.35)
        elif kind=='density': fig.colorbar(ax.hexbin(t,p,gridsize=55,bins='log',mincnt=1),ax=ax,label='Count (log scale)')
        else: ax.scatter(t,p-t,s=4,alpha=.35); ax.axhline(0,ls='--',color='black',lw=.9)
        if kind!='residual': ax.plot([lo,hi],[lo,hi],'k--',lw=.9);ax.set(xlim=(lo,hi),ylim=(lo,hi));ax.set_aspect('equal',adjustable='box')
        ax.set(xlabel=f'Reference [{label}]',ylabel=f'{"Residual" if kind=="residual" else "Prediction"} [{label}]',title=name)
        ax.text(.03,.97,f"RMSE {stat['RMSE']:.4g}\nMAE {stat['MAE']:.4g}",transform=ax.transAxes,va='top',bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
        fig.tight_layout();fig.savefig(out/f'{name}_{kind}.png',dpi=opts['dpi']);plt.close(fig)


def learning_curves(root,out,c):
    p=root/'logs/train_val_metrics.csv'
    if not p.is_file():return
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    with p.open() as f: rows=list(csv.DictReader(f))
    if not rows:return
    cols=[k for k in rows[0] if k in ('total_loss','total_loss_unw') or k.startswith('rmse_')]
    for k in cols:
        fig,ax=plt.subplots(figsize=(6,3.8));shown=False
        for split in ('train','val'):
            x=[];y=[]
            for row in rows:
                if row['split']!=split:continue
                try: v=float(row[k]); epoch=int(row['epoch'])
                except (ValueError,TypeError):continue
                if math.isfinite(v):x.append(epoch);y.append(v)
            if x:ax.plot(x,y,label=split);shown=True
        if shown: ax.set(xlabel='Epoch',ylabel=k);ax.legend();fig.tight_layout();fig.savefig(out/f'learning_{k}.png',dpi=c['plots']['dpi'])
        plt.close(fig)


def safe_name(key):
    if not key or not all(ch.isalnum() or ch=='_' for ch in key):raise ValueError(f'Unsupported target name {key!r}')
    return key
