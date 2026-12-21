"""Train both v0.4 layouts with inferred N and verify the real deployment artifact."""
import tempfile
from pathlib import Path
import numpy as np
import yaml
import torch
from mlp_qmmm import b_training, b_training_flex
from mlp_qmmm._training.losses import atom_tail
from test_trainers import sample
from test_md_stability import config, Static, Flex, static_args, frames, pack

def main():
    torch.set_num_threads(1)
    torch.manual_seed(72)
    cfg=config()
    cfg['model']['architecture']='egnn_v04'
    cfg['trainer']['species']=[1,6,7,8]
    cfg['model']['md_stability'].update(core_switches='7 8 0.72 1.02',pair_readout=True)
    s=Static(cfg).double().eval()
    cfg['model']['architecture']='egnn_v04_flex'
    f=Flex(cfg).double().eval()
    f.load_state_dict(s.state_dict())
    fs=frames(torch.double)
    a=[s(*static_args(x)) for x in fs]
    b=f(*pack(fs))
    for key in ('energy','intrinsic_energy','pair_energy','embedding_energy','qm_grad','mm_grad'):
        torch.testing.assert_close(torch.cat([d[key].reshape(-1) for d in a]),b[key].reshape(-1))
    assert a[1]['embedding_energy'].abs().max()==0
    row=torch.tensor([[1.,1.,1.],[4.,4.,4.],[8.,8.,8.]])
    assert atom_tail(row,torch.ones_like(row,dtype=torch.bool),dict(qm_batch=torch.tensor([0,0,1]),num_graphs=2),1)==6
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for i in range(12):
            frame=sample(i,5,3,False)
            frame['qm_Z']=np.array([6,7,1,8,12])
            frame['qm_coords']=np.array([[0.,0.,0.],[1.38+i*.005,0.,0.],[1.5,1.,0.],[0.,1.4,0.],[0.,3.5,0.]])
            np.savez(d/f'{i}.npz',**frame)
        for suffix,trainer in [('',b_training),('_flex',b_training_flex)]:
            cfg=yaml.safe_load((root/f'examples/trainer_eie-egnn-v04{suffix.replace("_","-")}.yaml').read_text())
            cfg['input']=str(d/'*.npz')
            cfg['adapter_kwargs']['max_mm']=5
            out=d/('run'+suffix)
            cfg['trainer'].update(device='cpu',epochs=2,out_dir=str(out),torch_num_threads=1)
            if not suffix:
                x=frame['qm_coords']
                dx=np.zeros_like(x)
                dx[1,0]=.02
                np.savez(d/'scan.npz',qm_Z=frame['qm_Z'],qm_coords=np.array([[x,x+dx]]),
                         qm_grad=np.array([[-dx,dx]]),mm_coords=frame['mm_coords'][None],
                         mm_Q=frame['mm_Q'][None])
                cfg['input']=str(d/'[0-9]*.npz')
                cfg['trainer'].update(scan_file=str(d/'scan.npz'),curvature_weight=.0001,repulsion_weight=.01)
            else:
                (d/'scan.npz').unlink()
            trainer.run(cfg)
            used=yaml.safe_load((out/'config_used.yml').read_text())
            assert used['trainer']['species']==[1,6,7,8,12]
            if suffix: continue
            import subprocess, sys
            subprocess.run([sys.executable,str(root/'tools/genesis_control.py'),str(out),'--n-qm','5','--max-mm','5'],check=True)
            assert 'species_z_ordered 1 6 7 8 12' in (out/'model_ctrl.txt').read_text()
            model=torch.jit.load(str(out/'model_md.pt')).eval().double()
            x=torch.tensor(frame['qm_coords'])[None]
            z=torch.tensor([[1,2,0,3,4]])
            y=torch.tensor(frame['mm_coords'])[None]
            q=torch.tensor(frame['mm_Q'])[None]
            def ev(x,y,mask=1):
                return model(x.clone(),z,y.clone(),q.clone(),torch.ones_like(q)*mask)
            pred=ev(x,y)
            assert ev(x,y,0)['embedding_energy'].abs().max()<1e-10
            torch.testing.assert_close(pred['energy'],sum(pred[k+'_energy'] for k in ['intrinsic','embedding','pair']))
            for key,coord in [('qm_grad',x),('mm_grad',y)]:
                dx=torch.zeros_like(coord)
                dx[0,1,0]=1e-5
                def energy(sign):
                    return (ev(x+sign*dx,y) if key=='qm_grad' else ev(x,y+sign*dx))['energy'].item()
                assert abs((energy(1)-energy(-1))/2e-5-pred[key][0,1,0].item())<1e-5
    print('PASS v04 static, flex, top-k, N, zero environment, finite differences, deployment')

if __name__=='__main__':
    main()
