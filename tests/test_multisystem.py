"""CPU regressions for named sources, normalization, staging and evaluation."""
import os, contextlib, copy, io, tempfile
from pathlib import Path
import numpy as np
import torch
from mlp_qmmm.core.normalization import fit_reference, reference_for, apply_reference
from mlp_qmmm.core.multisystem import make_split, filter_split, load_frames
from mlp_qmmm.core.schema import validate_config
from mlp_qmmm._training.config import resolve_config
from mlp_qmmm._evaluation.engine import run as evaluate
from mlp_qmmm import b_training, b_training_flex
from test_trainers import cfg_for, sample

def run(c):
    with contextlib.redirect_stdout(io.StringIO()):
        return (b_training_flex if c['model']['architecture'].endswith('flex') else b_training).run(c)

def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); data=[]
        for s,nq,units in [('A',2,'ev'),('B',3,'hartree')]:
            base=root/s; base.mkdir(); files=[]
            for i in range(12):
                f=sample(i,nq,1+i%3,True)
                f['E_high']=np.array([-1000.*nq+.1*i]); f.pop('E_low'); f.pop('qm_grad_low');f.pop('mm_grad_low')
                if units=='hartree':
                    f['E_high']/=27.211386245988
                    for k in ('qm_grad_high','mm_grad_high'): f[k]/=51.4220674763
                p=base/f'window_{i//4}_frame_{i:02d}.npz';np.savez(p,**f);files.append(str(p))
            data.append(dict(name=s,input=files,window_regex=r'window_(\d+)_',formal_charge=-2,multiplicity=1,adapter_kwargs={'energy_unit':units,'gradient_unit':'hartree/bohr' if units=='hartree' else 'ev/angstrom'}))
        c=cfg_for('dpmm_flex',[],root/'run',mode='high_demean',schedule='exponential');c.pop('input');c['datasets']=data
        c.update(energy_normalization={'method':'system_mean','scale':'std'},outlier_detection={'enabled':True,'group_by':'system_id','min_group_frames':3},split={'strategy':'grouped_window'},sampling={'strategy':'uniform_systems'},storage={'backend':'memory','chunk_frames':3,'shard_frames':4})
        c['trainer'].update(print_units='kcal/mol',epochs=2,export_script=False,early_stop_patience=0,rot_aug=False,val_rot_eval=False,test_rot_eval=False,max_qm_atoms_per_batch=7,max_qmmm_pairs_per_batch=16)
        validate_config('trainer',c); r=resolve_config(c,True); stores=[]
        for backend in ('memory','indexed','sharded'):
            cc=copy.deepcopy(r);cc['storage']['backend']=backend
            store,h=load_frames(cc,True,root/('cache_'+backend),lambda _:None); stores.append((store,h))
        assert len(set(h for _,h in stores))==1
        for j in range(len(stores[0][0])):
            for k,v in stores[0][0][j].items():
                for st,_ in stores[1:]: np.testing.assert_array_equal(v,st[j][k])
        meta=stores[0][0].metadata;split=make_split(meta,r);split,report=filter_split(meta,split,r)
        for sys in ('A','B'):
            groups=[{str(meta[i]['window_id']) for i in split[k] if str(meta[i]['system_id'])==sys} for k in ('train','val','test')]
            assert not groups[0]&groups[1] and not groups[0]&groups[2] and not groups[1]&groups[2]
        for method in ('none','global_mean','system_mean','composition_mean','atomic_reference','atomic_reference_zscore','atomic_system'):
            n=fit_reference(meta,split['train'],'high_demean',{'method':method}); f=apply_reference(stores[0][0][0],n)
            assert abs(float(f['energy'][0])*n['scale_eV']+reference_for(f,n)-float(f['E_high'][0]))<3e-4
            np.testing.assert_array_equal(f['qm_grad_high'],stores[0][0][0]['qm_grad_high'])
        norm=fit_reference(meta,split['train'],'high_demean',{'method':'atomic_reference'});assert norm['rank']==2 and norm['rank_deficient']
        bad=dict(meta[0]);bad['qm_Z']=np.array([6])
        try: reference_for(bad,norm)
        except ValueError: pass
        else: raise AssertionError('unsupported atomic composition accepted')
        changed=copy.deepcopy(meta);changed[split['val'][0]]['E_high']=np.array([1e9]); assert fit_reference(changed,split['train'],'high_demean',{'method':'system_mean'})==fit_reference(meta,split['train'],'high_demean',{'method':'system_mean'})
        split2,rep2=filter_split(changed,make_split(meta,r),r);assert report['thresholds']==rep2['thresholds'] and split==split2
        # A train-only outlier must be removed; validation remains untouched.
        noisy=copy.deepcopy(meta); noisy[split['train'][0]]['E_high']=np.array([1e9])
        tight=copy.deepcopy(r);tight['outlier_detection']['energy_fence_k']=1.5
        filtered,report2=filter_split(noisy,make_split(meta,r),tight)
        assert split['train'][0] not in filtered['train'] and filtered['val']==split['val'] and filtered['test']==split['test']
        held=copy.deepcopy(r);held['split']={'strategy':'leave_one_system_out','test_systems':['B']}
        hs=make_split(meta,held);assert {str(meta[i]['system_id']) for i in hs['test']}=={'B'} and not any(str(meta[i]['system_id'])=='B' for i in hs['train']+hs['val'])
        # A single parser pool preserves ordering and numeric content.
        parallel=copy.deepcopy(r);parallel['adapter_kwargs']['workers']=2;parallel['storage']['backend']='indexed'
        _,phash=load_frames(parallel,True,root/'parallel_cache',lambda _:None);assert phash==stores[0][1]
        print('References, mixed units, storage equality, grouped split and training-only fitting PASS',flush=True)
        results=[]
        for backend in ('memory','indexed','sharded'):
            cc=copy.deepcopy(c);cc['storage']['backend']=backend;cc['trainer']['out_dir']=str(root/('run_'+backend))
            run(cc);path=root/('run_'+backend);results.append(torch.load(path/'last.pt',weights_only=True))
            with np.load(path/'test_data.npz',allow_pickle=False) as z:assert set(z['system_id'].tolist())=={'A','B'}
            ec=dict(run_dir=str(path),output_dir=str(root/('eval_'+backend)),device='cpu',plots={'enabled':False},symmetry={'enabled':False},benchmark={'enabled':False})
            with contextlib.redirect_stdout(io.StringIO()): out=evaluate(ec)
            assert {r['system_id'] for r in out['per_system_metrics']}=={'A','B'}
            print(backend,'packed training and saved evaluation PASS',flush=True)
        for s in results[1:]:
            for k,v in results[0]['model_state'].items():torch.testing.assert_close(v,s['model_state'][k],rtol=0,atol=0)
        full=copy.deepcopy(c);full['storage']['backend']='sharded';full['trainer'].update(epochs=3,out_dir=str(root/'full'));run(full)
        cont=copy.deepcopy(c);cont['storage']['backend']='sharded';cont['trainer'].update(epochs=3,out_dir=str(root/'continued'),resume_from=str(root/'run_sharded'/'last.pt'));run(cont)
        st=torch.load(root/'continued'/'last.pt',weights_only=True);target=torch.load(root/'full'/'last.pt',weights_only=True)
        for k,v in target['model_state'].items():torch.testing.assert_close(v,st['model_state'][k],rtol=0,atol=0)
        ec=dict(run_dir=str(root/'run_memory'),output_dir=str(root/'external'),device='cpu',dataset={'source':'external','datasets':data},plots={'enabled':False},symmetry={'enabled':False},benchmark={'enabled':False})
        with contextlib.redirect_stdout(io.StringIO()): out=evaluate(ec)
        assert out['frames']==24 and len({r['system_id'] for r in out['per_system_metrics']})==2
        # Multiworker lazy reads from SQLite, with same numerical training results.
        workers=copy.deepcopy(c);workers['storage']['backend']='sharded';workers['trainer'].update(num_workers=int(os.environ.get("MLPQMMM_TEST_WORKERS","2")),out_dir=str(root/'worker_run'));run(workers)
        wstate=torch.load(root/'worker_run'/'last.pt',weights_only=True)
        for k,v in results[0]['model_state'].items():torch.testing.assert_close(v,wstate['model_state'][k],rtol=0,atol=0)
        # Delta mode + zero-MM missing derivative arrays, optional metadata and streamed archive.
        delta_dir=root/'delta';delta_dir.mkdir();paths=[]
        for i in range(9):
            f=sample(i,2+i%2,0 if i%2 else 2,True)
            if i%2:
                f.pop('mm_grad_high');f.pop('mm_grad_low')
            p=delta_dir/f'{i:02d}.npz';np.savez(p,**f);paths.append(p)
        dc=cfg_for('dpmm_flex',paths,root/'delta_run',mode='diff_zscore');dc['storage']={'backend':'indexed','chunk_frames':2};dc['trainer'].update(epochs=1,export_script=False,val_rot_eval=False,test_rot_eval=False);run(dc)
        ds=torch.load(root/'delta_run'/'last.pt',weights_only=True);assert ds['energy_normalization']['method']=='global_mean' and ds['energy_normalization']['scale_eV']>0
        print('Parallel parser, multiworker disk loading, real outlier exclusion, held-out system and delta/empty-MM tests PASS',flush=True)
        print('Cross-backend exact parameters, multisystem resume and external evaluation PASS',flush=True)
        for arch in ('egnn_flex','dpmm','egnn'):
            cc=cfg_for(arch,[],root/arch,mode='high_demean');cc.pop('input');cc['datasets']=data if arch.endswith('flex') else data[:1];cc['energy_normalization']={'method':'atomic_reference'};cc['trainer'].update(epochs=1,export_script=False,val_rot_eval=False,test_rot_eval=False);cc['storage']={'backend':'indexed','chunk_frames':4};run(cc)
            print(arch,'multisystem pipeline PASS',flush=True)
if __name__=='__main__':main()
