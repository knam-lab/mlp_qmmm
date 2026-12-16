"""Evaluation: engine implementation."""
from __future__ import annotations

from mlp_qmmm._evaluation.artifacts import load_run
from mlp_qmmm._evaluation.config import resolve_config
from mlp_qmmm._evaluation.data import build_dataset, get_frames
from mlp_qmmm._evaluation.inference import collect, diagnostics
from mlp_qmmm._evaluation.reporting import csv_write, learning_curves, metrics, plots, representations, safe_name
from mlp_qmmm.core.artifacts import write_json, write_yaml
from mlp_qmmm.core.contracts import region_key
from mlp_qmmm.core.metrics import unit_for
from mlp_qmmm.core.normalization import system, reference_for
from mlp_qmmm.core.manifest import load_manifest
from mlp_qmmm.core.schema import schema
from pathlib import Path
import argparse
import csv
import numpy as np
import time
import torch
import yaml


def run(user):
    c=resolve_config(user); torch.manual_seed(c['seed']); rng=np.random.default_rng(c['seed'])
    root,io,cfg,model,device,flex,inputs,norm,path,source=load_run(c)
    out=Path(c['output_dir']).expanduser().resolve() if c['output_dir'] else root/'evaluation'
    if out==root or out in root.parents or out==root/'logs' or root/'logs' in out.parents:raise ValueError('Use a separate evaluation directory; training artifacts must not be overwritten')
    # Protect other training runs and known artifact directories too.
    if (out/'model_io.json').exists() or (out/'run_manifest.json').exists():
        raise ValueError('Evaluation output must not be a training run directory')
    if out.exists() and any(out.iterdir()):
        if not c['overwrite'] or not (out/'testing_config_used.yml').is_file():
            raise FileExistsError(f'{out} is not an empty or recognized evaluation directory; choose a new output_dir')
    frames=get_frames(c,root,flex,norm,cfg)
    dataset,keys,masks,species=build_dataset(c,frames,io,cfg,flex,inputs,norm)
    for k in keys:safe_name(k)
    center=cfg.get('trainer',{}).get('center',True) if c['center'] is None else c['center']
    if c['bridge_meta'] and (flex or source!='torchscript' or path.resolve()!=(root/'model_script.pt').resolve() or norm['scale_eV']!=1 or norm['reference_eV']!=0 or norm.get('method','legacy') not in ('legacy','none')):
        raise ValueError('Legacy bridge requires explicit model_source=torchscript, the standard model_script.pt, static layout and raw energy normalization')
    out.mkdir(parents=True,exist_ok=True)
    pd=out/'plots';pd.mkdir(exist_ok=True)
    if c['overwrite']:
        for name in ('test_metrics.csv','test_metrics.json','per_frame_metrics.csv','per_system_metrics.csv','predictions_test.npz','symmetry_checks.csv','benchmark.json','bridge_meta.txt','model_stats.json','testing_config_used.yml'):
            (out/name).unlink(missing_ok=True)
        for item in (*out.glob('*_true_pred.csv'), *pd.glob('*_parity.png'), *pd.glob('*_density.png'), *pd.glob('*_residual.png'), *pd.glob('learning_*.png')):
            if item.is_file(): item.unlink()
    print(f'\nMLP-QMMM | MODEL EVALUATION\nModel: {type(model).__name__} | {source} | {device}\nLayout: {"packed" if flex else "dense"} | {len(dataset)} frames\nEnergy mode: {norm["mode"]} | reference={norm["reference_eV"]:.8g} | scale={norm["scale_eV"]:.8g}\nOutput: {out}\n',flush=True)
    start=time.perf_counter(); data=collect(model,dataset,keys,masks,inputs,norm,device,flex,c,center)
    rows=[]; frame_rows=[]; arrays={}; system_rows=[]
    for k,blocks in data.items():
        factor,label=unit_for(k,c['units']); vector=bool(region_key(k) and 'grad' in k)
        by_rep={}; frame_squares={}; frame_absolutes={}; by_system={}
        for i,(p,t,m) in enumerate(blocks):
            p,t=p*factor,t*factor
            for rep,pp,tt in representations(p,t,m,vector,c['vector_mode']):
                by_rep.setdefault(rep,[]).append((pp,tt)); s=metrics(pp,tt)
                group=system(frames[i]); by_system.setdefault((group,rep),[]).append((pp,tt))
                frame_rows.append(dict(frame=i,system_id=group,key=k,representation=rep,units=label,**s))
                if s['N']:
                    frame_squares.setdefault(rep,[]).append(s['RMSE']**2);frame_absolutes.setdefault(rep,[]).append(s['MAE'])
        for (group,rep),parts in by_system.items():
            p=np.concatenate([x[0] for x in parts]); t=np.concatenate([x[1] for x in parts]); system_rows.append(dict(system_id=group,key=k,representation=rep,units=label,**metrics(p,t)))
        for rep,parts in by_rep.items():
            p=np.concatenate([x[0] for x in parts]);t=np.concatenate([x[1] for x in parts]);s=metrics(p,t)
            fs=frame_squares.get(rep,[]); fa=frame_absolutes.get(rep,[])
            row=dict(key=k,representation=rep,units=label,**s,frame_equal_RMSE=float(np.sqrt(np.mean(fs))) if fs else None,frame_equal_MAE=float(np.mean(fa)) if fa else None,valid_frames=len(fs),mean_angle_deg=None,angle_pairs=None)
            rows.append(row); name=f'{k}_{rep}'
            if c['export']['csv']:
                with (out/f'{name}_true_pred.csv').open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(['reference','prediction']);w.writerows(zip(t,p))
            if c['plots']['enabled'] and len(p):plots(pd,name,p,t,label,s,c,rng)
        if vector:
            errors=[];angles=[];frame_errors=[]
            for p,t,m in blocks:
                valid=m.all(-1);p,t=p[valid],t[valid];err=np.linalg.norm(p-t,axis=-1)*factor;errors.extend(err)
                if len(err): frame_errors.append(err)
                pn=np.linalg.norm(p,axis=-1);tn=np.linalg.norm(t,axis=-1);v=(pn>1e-12)&(tn>1e-12)
                angles.extend(np.degrees(np.arccos(np.clip((p[v]*t[v]).sum(-1)/(pn[v]*tn[v]),-1,1))))
            # Vector difference norm is not a magnitude-difference RMSE.
            rows.append(dict(key=k,representation='vector_error',units=label,N=len(errors),MAE=float(np.mean(errors)) if errors else None,RMSE=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,R2=None,bias=None,frame_equal_RMSE=float(np.sqrt(np.mean([np.mean(x*x) for x in frame_errors]))) if frame_errors else None,frame_equal_MAE=float(np.mean([x.mean() for x in frame_errors])) if frame_errors else None,valid_frames=len(frame_errors),mean_angle_deg=float(np.mean(angles)) if angles else None,angle_pairs=len(angles)))
            if angles: print(f'  {k}: mean angular error {np.mean(angles):.3g} deg ({len(angles)} nonzero vector pairs)')
        if c['export']['predictions']:
            if region_key(k):
                arrays[k+'_ptr']=np.r_[0,np.cumsum([len(x[0]) for x in blocks])].astype(np.int64)
                for j,suffix in enumerate(('pred','true','mask')):arrays[k+'_'+suffix]=np.concatenate([x[j] for x in blocks],axis=0)
            else:
                for j,suffix in enumerate(('pred','true','mask')):arrays[k+'_'+suffix]=np.stack([x[j] for x in blocks])
    csv_write(out/'test_metrics.csv',rows)
    csv_write(out/'per_system_metrics.csv',system_rows)
    if c['export']['per_frame']:csv_write(out/'per_frame_metrics.csv',frame_rows)
    if c['export']['predictions']:
        for r in ('qm','mm'):
            arrays[r+'_ptr']=np.r_[0,np.cumsum([len(f[r+'_coords']) for f in frames])].astype(np.int64)
        arrays['system_id']=np.array([system(f) for f in frames]); arrays['energy_reference_eV']=np.array([reference_for(f,norm) for f in frames]); arrays['qm_Z']=np.concatenate([f['qm_Z'] for f in frames]);arrays['mm_Q']=np.concatenate([f['mm_Q'] for f in frames]);arrays['num_graphs']=np.array(len(frames));np.savez_compressed(out/'predictions_test.npz',**arrays)
    if c['plots']['enabled'] and c['plots']['learning_curves']:learning_curves(root,pd,c)
    checks,bench=diagnostics(model,dataset,inputs,device,flex,c,norm,center)
    if checks:csv_write(out/'symmetry_checks.csv',checks)
    if bench:write_json(out/'benchmark.json',bench)
    if c['bridge_meta']:
        if flex:raise ValueError('Legacy bridge metadata is only defined for fixed-QM static models')
        if norm['scale_eV']!=1 or norm['reference_eV']!=0 or norm.get('method','legacy') not in ('legacy','none'):raise ValueError('Legacy bridge cannot restore normalized energy; use only raw-energy models')
        if not (root/'model_script.pt').is_file():raise ValueError('Legacy bridge requires model_script.pt')
        n=len(frames[0]['qm_coords']);nm=max(len(f['mm_coords']) for f in frames)
        (out/'bridge_meta.txt').write_text(f'n_qm {n}\nmax_mm {nm}\nn_types {len(species)}\nspecies_z_ordered '+ ' '.join(map(str,species))+'\n')
    summary=dict(run_dir=str(root),model_file=str(path),model_source=source,layout='packed' if flex else 'dense',device=str(device),frames=len(frames),species=species,normalization=norm,report_units=c['units'],prediction_archive_units='physical eV-based',dataset_source=c['dataset']['source'],elapsed_seconds=time.perf_counter()-start,parameters_total=sum(p.numel() for p in model.parameters()),parameters_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),buffers=sum(b.numel() for b in model.buffers()),metrics=rows,per_system_metrics=system_rows,benchmark=bench,symmetry_checks=len(checks))
    write_json(out/'model_stats.json',{'num_parameters_total':summary['parameters_total'],'num_parameters_trainable':summary['parameters_trainable'],'num_buffers':summary['buffers'],'files':{p.name:p.stat().st_size for p in (root/'model_script.pt',root/'model_state.pt',path) if p.is_file()}})
    write_json(out/'test_metrics.json',summary);write_yaml(out/'testing_config_used.yml',c)
    print('\nTarget                          Representation      RMSE            Units')
    for r in rows: print(f"{r['key']:31s} {r['representation']:17s} {r['RMSE']:13.6g}   {r['units']}" if r['RMSE'] is not None else f"{r['key']:31s} {r['representation']:17s}          n/a   {r['units']}")
    print(f'\nEvaluation complete: {out}',flush=True);return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',nargs='?',help='Testing YAML or legacy run directory');p.add_argument('--check-config',action='store_true');p.add_argument('--schema',action='store_true');p.add_argument('--device');p.add_argument('--batch_size',type=int);p.add_argument('--units',choices=['ev','kcal']);p.add_argument('--vector_mode',choices=['component','magnitude','both']);p.add_argument('--max_points',type=int)
    args=p.parse_args()
    if args.schema:
        import json
        print(json.dumps(schema('tester'),indent=2));return
    if not args.config:p.error('Specify testing YAML or a run directory')
    path=Path(args.config);user={'run_dir':str(path)} if path.is_dir() else yaml.safe_load(path.read_text())
    for k in ('device','batch_size','units','vector_mode'):
        v=getattr(args,k)
        if v is not None:user[k]=v
    if args.max_points is not None:user.setdefault('plots',{})['max_points']=args.max_points
    if args.check_config:print(yaml.safe_dump(resolve_config(user),sort_keys=False));return
    run(user)
