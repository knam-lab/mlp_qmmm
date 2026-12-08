"""CPU epoch-boundary restart tests for all built-in architectures."""
import contextlib
import copy
import csv
import io
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import torch
from mlp_qmmm import b_training, b_training_flex
from mlp_qmmm._training import engine
from test_trainers import sample, cfg_for

class Interrupted(Exception): pass

def load(p): return torch.load(p,map_location='cpu',weights_only=True)

def run(cfg):
    mod=b_training_flex if cfg['model']['architecture'].endswith('flex') else b_training
    with contextlib.redirect_stdout(io.StringIO()): return mod.run(cfg)

def main():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        for arch,schedule in [('dpmm','plateau'),('egnn','mixed'),('dpmm_flex','exponential'),('egnn_flex','onecycle')]:
            flex=arch.endswith('flex'); base=root/arch; base.mkdir()
            files=[]
            for i in range(12):
                p=base/f'{i:02d}.npz';np.savez(p,**sample(i,2+i%3 if flex else 3,i%4 if flex else 3,flex));files.append(p)
            cfg=cfg_for(arch,files,base/'full',mode='high_demean',schedule=schedule)
            cfg['trainer'].update(epochs=4,export_script=False,early_stop_patience=0)
            if flex: cfg['trainer'].update(max_qm_atoms_per_batch=7,max_qq_pairs_per_batch=20,max_qmmm_pairs_per_batch=24)
            run(cfg)
            interrupted=copy.deepcopy(cfg);interrupted['trainer']['out_dir']=str(base/'part')
            original=engine.save_torch
            def save(path,state):
                original(path,state)
                if path.name=='last.pt' and state['epoch']==2: raise Interrupted
            with patch.object(engine,'save_torch',save):
                try: run(interrupted)
                except Interrupted: pass
                else: raise AssertionError('did not interrupt')
            before=(base/'part'/'last.pt').read_bytes()
            resumed=copy.deepcopy(cfg);resumed['trainer'].update(out_dir=str(base/'resume'),resume_from=str(base/'part'/'last.pt'))
            summary=run(resumed)
            full,after=load(base/'full'/'last.pt'),load(base/'resume'/'last.pt')
            assert after['epoch']==4 and summary['run']['start_epoch']==3
            for k,v in full['model_state'].items(): torch.testing.assert_close(v,after['model_state'][k],rtol=0,atol=0)
            assert full['scheduler_state']==after['scheduler_state']
            assert full['continuation']==after['continuation']
            assert full['energy_normalization']==after['energy_normalization']
            assert (base/'part'/'last.pt').read_bytes()==before
            with (base/'resume'/'logs'/'train_val_metrics.csv').open() as f:
                assert [int(r['epoch']) for r in csv.DictReader(f) if r['split']=='train']==[1,2,3,4]
            assert load(base/'resume'/'ckpt.pt')['epoch']==load(base/'full'/'ckpt.pt')['epoch']
            print(arch,schedule,'interrupted/resumed exact CPU parameter equality PASS',flush=True)
            if arch=='dpmm':
                # Legacy checkpoints lack RNG / history metadata.
                legacy=base/'legacy';legacy.mkdir()
                for name in ('ckpt.pt','last.pt'):
                    st=load(base/'part'/name)
                    for k in ('rng_state','continuation','data_sha256'): st.pop(k)
                    st['cfg']['trainer'].pop('resume_from',None);st['cfg']['trainer'].pop('pretrained_from',None)
                    torch.save(st,legacy/name)
                legacy_cfg=copy.deepcopy(resumed);legacy_cfg['trainer'].update(out_dir=str(base/'legacy_resume'),resume_from=str(legacy/'last.pt'))
                run(legacy_cfg)
                print('legacy checkpoint resume PASS',flush=True)
                pre=copy.deepcopy(cfg);pre['trainer'].update(out_dir=str(base/'pre'),pretrained_from=str(base/'part'/'last.pt'),epochs=1);pre['optim']['lr']=.0002
                # New dataset with changed energy zero and split.
                changed=[]
                for i,p in enumerate(files):
                    with np.load(p) as z: f=dict(z)
                    f['E_high']+=15
                    new=base/f'changed{i}.npz';np.savez(new,**f);changed.append(str(new))
                pre['input']=changed
                run(pre)
                pstate=load(base/'pre'/'last.pt');assert pstate['epoch']==1
                assert pstate['energy_normalization']['reference_eV']==full['energy_normalization']['reference_eV']
                assert pstate['lr']==.0002
                pre2=copy.deepcopy(pre);pre2['trainer'].update(out_dir=str(base/'pre2'),pretrained_from=None,resume_from=str(base/'pre'/'last.pt'),epochs=2)
                run(pre2)
                print('pretrained new dataset / preserved normalization / subsequent resume PASS',flush=True)
                # Wrong data with same paths and split must be rejected.
                with np.load(files[0]) as z: f=dict(z)
                f['qm_coords']+=.01;np.savez(files[0],**f)
                bad=copy.deepcopy(resumed);bad['trainer']['out_dir']=str(base/'bad')
                try: run(bad)
                except ValueError as e: assert 'dataset changed' in str(e),str(e)
                else: raise AssertionError('changed dataset accepted')
                print('changed dataset rejected PASS',flush=True)
        print('ALL RESTART TESTS PASSED')
if __name__=='__main__':main()
