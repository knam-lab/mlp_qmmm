"""CPU regression checks. Run from an environment with the updated mlp_qmmm package."""
import contextlib
import io
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from mlp_qmmm import b_training, b_training_flex
from mlp_qmmm.trainer_utils import (reduce_stats, EpochMetrics, LossEngine, resolve_config,
                                    split_indices, collate_flex, collate_static, prepare_batch, BudgetBatchSampler)


def sample(i, nq, nm, mixed):
    rng=np.random.default_rng(i+13)
    q=rng.normal(size=(nq,3))
    m=rng.normal(size=(nm,3))+3
    z=np.resize([6,1,8] if mixed else [6,1],nq)
    charge=rng.choice([-.2,.3],size=nm)
    if nm>1: charge[0]=0
    return dict(E_high=np.array([-2000.+i*.4+(.02*i*i)]),E_low=np.array([-2000.+i*.4]),
        N_qm=np.array([nq]),N_mm=np.array([nm]),qm_idx=np.arange(nq)+1,qm_Z=z,qm_Q=np.zeros(nq),qm_coords=q,
        qm_grad_high=rng.normal(size=(nq,3))*.02,qm_grad_low=np.zeros((nq,3)),mm_idx=np.arange(nm)+nq+1,
        mm_Q=charge,mm_coords=m,mm_type=np.ones(nm),mm_grad_high=rng.normal(size=(nm,3))*.01,mm_grad_low=np.zeros((nm,3)))


def cfg_for(arch, paths, out, *, mode='diff_zscore', schedule='plateau'):
    egnn='egnn' in arch
    m=dict(architecture=arch, n_types=3,
           descriptor=dict(Cs=8,Cv=4,n_layers=1,n_rbf=4,msg_hidden=[8],upd_hidden=[8],factorized_messages=True,shared_message_mlp=True,smooth_message_cutoff=True) if egnn else dict(neuron=[4,8],axis_neuron=2),
           esp=dict(Cs_phi=4,phi_hidden=[8],E_gate_hidden=[8]) if egnn else dict(neuron=[4,8],axis_neuron=2),
           fitting_net=dict(neuron=[8,8]))
    if egnn: m['local_mm']=dict(enabled=True,n_rbf=4,hidden=[8],rc=4.)
    grad={'diff':'qm_dgrad','high':'qm_grad_high','low':'qm_grad_low'}[mode.split('_')[0]]
    mm={'diff':'mm_dgrad','high':'mm_grad_high','low':'mm_grad_low'}[mode.split('_')[0]]
    return dict(adapter='numpy',input=[str(x) for x in paths],adapter_kwargs=dict(energy_mode=mode,energy_outlier=False,write_summary=False,max_mm=5 if not arch.endswith('flex') else None),model=m,
        trainer=dict(device='cpu',out_dir=str(out),epochs=2,batch_size=2,val_fraction=.25,test_fraction=.25,rot_aug=True,val_rot_eval=True,test_rot_eval=True,print_units='kcal',torch_num_threads=1,export_script=not arch.endswith('flex')),
        losses=dict(energy=dict(type='mse'),**{grad:dict(type='mse'),mm:dict(type='mse')}),optim=dict(lr=.001,schedule=schedule),weighting=dict(uncertainty=True))


def test_reduction():
    v=torch.ones((2,3,3)); mask=torch.tensor([[True,True,False],[True,False,False]])[:,:,None].expand_as(v)
    a,b=reduce_stats(v,mask,batch={},region='mm',frame_equal=False)
    assert a==9 and b==9
    a,b=reduce_stats(v,mask,batch={},region='mm',frame_equal=True)
    assert a==2 and b==2
    packed=v.reshape(6,3); pm=mask.reshape(6,3)
    a,b=reduce_stats(packed,pm,batch={'num_graphs':2,'mm_batch':torch.tensor([0,0,0,1,1,1])},region='mm',frame_equal=True)
    assert a==2 and b==2
    a,b=reduce_stats(torch.empty((0,3)),torch.empty((0,3),dtype=torch.bool),batch={'num_graphs':2,'mm_batch':torch.empty(0,dtype=torch.long)},region='mm',frame_equal=True)
    assert a==0 and b==0
    acc=EpochMetrics(['x'],torch.device('cpu'))
    acc.add(torch.tensor(1.),{'x':torch.tensor([1.,1.,1.])},{'x':1.},.1)
    acc.add(torch.tensor(9.),{'x':torch.tensor([27.,27.,3.])},{'x':1.},.1)
    assert abs(acc.finish()['rmse']['x']-np.sqrt(7))<1e-12
    print('Mask counts, empty packed region, pooled RMSE PASS')


def test_scaling():
    cfg=resolve_config(dict(adapter='numpy',input='dummy',adapter_kwargs={'energy_mode':'diff_zscore'},model={'architecture':'dpmm'},losses={'energy':{},'qm_dgrad':{}}),False)
    eng=LossEngine(cfg,{'scale_eV':4.},None,.001)
    p={'energy':torch.tensor([[2.]]),'qm_dgrad':torch.ones((1,2,3))}
    b={'targets':{'energy':torch.tensor([[1.]]),'qm_dgrad':torch.ones((1,2,3))*4}}
    loss,stats,_=eng(p,b,.001)
    assert stats['energy'][1]==16 and stats['qm_dgrad'][1]==0
    print('Normalized energy and physical derivative/RMSE scaling PASS')


def main():
    torch.set_num_threads(1)
    test_reduction();test_scaling()
    with tempfile.TemporaryDirectory() as root:
        d=Path(root)
        for arch,sched in [('dpmm','plateau'),('egnn','mixed'),('dpmm_flex','exponential'),('egnn_flex','onecycle')]:
            flex=arch.endswith('flex')
            paths=[]
            for i in range(12):
                p=d/f'{arch}_{i:02d}.npz';np.savez(p,**sample(i,2+i%3 if flex else 3, i%4 if flex else 3,flex));paths.append(p)
            out=d/arch;cfg=cfg_for(arch,paths,out,schedule=sched)
            if flex: cfg["trainer"].update(max_qm_atoms_per_batch=7,max_qq_pairs_per_batch=20,max_qmmm_pairs_per_batch=24)
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                summary=(b_training_flex if flex else b_training).run(cfg)
            assert summary['run']['epochs_ran']==2
            ck=torch.load(out/'ckpt.pt',weights_only=True)
            assert ck['mtl_state'] is not None and ck['scheduler_state']['kind']==sched
            assert ck['cfg']['trainer']['species']==([1,6,8] if flex else [1,6])
            idx=json.loads((out/'split_indices.json').read_text())
            # The filenames are already sorted; reference and scale must use training indices.
            vals=np.array([.02*i*i for i in idx['train']]); norm=json.loads((out/'energy_normalization.json').read_text())
            np.testing.assert_allclose(norm['reference_eV'],vals.mean(),atol=1e-10)
            np.testing.assert_allclose(norm['scale_eV'],vals.std(),atol=1e-10)
            with np.load(out/'test_data.npz',allow_pickle=False) as data:
                assert ('qm_batch' in data)==flex
                if flex: assert data['qm_ptr'][-1]==len(data['qm_coords'])
            if not flex: assert (out/'model_script.pt').exists(),captured.getvalue()
            assert (out/'test_metrics_rot.json').exists()
            assert (out/'last.pt').exists()
            try: (b_training_flex if flex else b_training).run(cfg)
            except FileExistsError: pass
            else: raise AssertionError('overwrite guard failed')
            print(arch, 'two epochs,',sched,', normalization, rotated eval, checkpoint and export PASS')
        # High-/low-only training: remove the opposite level, keep generic loss aliases.
        for mode in ('high_demean','low_demean'):
            paths=[]
            level=mode.split('_')[0]
            other='low' if level=='high' else 'high'
            for i in range(8):
                f=sample(i,3,2,False)
                for k in list(f):
                    if k.endswith('_'+other): del f[k]
                p=d/f'{mode}_{i}.npz';np.savez(p,**f);paths.append(p)
            out=d/mode;cfg=cfg_for('dpmm',paths,out,mode=mode,schedule='none')
            cfg['losses']={'energy':{},'qm_grad':{},'mm_grad':{}}
            cfg['trainer'].update(epochs=3,test_fraction=0,export_script=False,goal_stop={'enabled':True,'thresholds':{'energy':1e9},'patience':1})
            with contextlib.redirect_stdout(io.StringIO()): summary=b_training.run(cfg)
            assert summary['run']['stop_reason']=='goal_stop' and summary['run']['epochs_ran']==1
            assert not (out/'test_data.npz').exists()
            print(mode,'generic labels, no-test split and goal stop PASS')
        # Real CHARMM adapter, including padded and empty MM regions.
        paths=[]
        for i in range(10):
            p=d/f'charmm_{i}.log';n=0 if i==0 else 2
            p.write_text(f'!E: {-1000+i*.02} -1000\n!QM region: 2\n1 6 0.2 1 2 3 0.1 0.2 0.3 0.4 0.5 0.6\n2 1 0.0 2 3 4 0.1 0.2 0.3 0.4 0.5 0.6\n!MM region: {n}\n'+('3 1 0.5 4 5 6 1 2 3 4 5 6\n4 1 0 7 8 9 1 2 3 4 5 6\n' if n else ''));paths.append(p)
        for arch in ('dpmm','dpmm_flex'):
            cfg=cfg_for(arch,paths,d/f'charmm_{arch}',mode='diff_demean')
            cfg['adapter']='charmmmndo97mts';cfg['adapter_kwargs'].update(max_mm=5)
            cfg['trainer'].update(epochs=1,export_script=False)
            with contextlib.redirect_stdout(io.StringIO()): summary=(b_training_flex if arch.endswith('flex') else b_training).run(cfg)
            assert summary['run']['epochs_ran']==1
            print(arch,'CHARMM adapter integration PASS')
        assert split_indices(5,.2,0,42)['test']==[]
    print('ALL TESTS PASSED')

if __name__=='__main__': main()
