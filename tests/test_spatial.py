"""Numerical checks and training smoke test for all six recommended presets."""
import contextlib,io,json,tempfile
from pathlib import Path
import numpy as np
import torch
import yaml
from test_trainers import sample
from mlp_qmmm import b_training,b_training_flex
from mlp_qmmm.core.contracts import MODELS
from mlp_qmmm.core.schema import validate_config
from mlp_qmmm._training.spatial import distances,mm_objective,balance
from mlp_qmmm._training.config import resolve_config


def test_weights():
    # The second graph must ignore the close QM site in graph 0.
    batch=dict(qm_coords=torch.tensor([[0.,0,0],[10.,0,0]]),
               mm_coords=torch.tensor([[1.,0,0],[9.,0,0],[0.,0,0],[1.,0,0]]),
               num_graphs=2,qm_batch=torch.tensor([0,1]),mm_batch=torch.tensor([0,0,0,1]))
    d=distances(batch)
    torch.testing.assert_close(d,torch.tensor([1.,9.,0.,9.]))
    m=torch.tensor([True,True,False,True])[:,None].expand(-1,3)
    x=torch.tensor([2.,4.,99.,3.])[:,None].expand(-1,3).requires_grad_()
    t=dict(mm_distance_weighting=True,mm_floor=.1,mm_radius=1.,mm_power=2.,mm_top_k=1,mm_tail_fraction=.2)
    result=mm_objective(x.square(),m,batch,d,t)
    a,b=.55,.1+.9/82
    expected=(.8*(a*4+b*16)/(a+b)+.2*16+9)/2
    torch.testing.assert_close(result,torch.tensor(expected))
    by_count=mm_objective(x.square(),m,batch,d,dict(t,mm_equal_frame_weight=False))
    torch.testing.assert_close(by_count,(4*result-9)/3)
    result.backward()
    assert x.grad[2].abs().sum()==0
    empty=mm_objective(x.square(),torch.zeros_like(m),batch,d,t)
    assert empty==0
    p=torch.tensor(1.,requires_grad=True)
    loss,n=balance(dict(a=p,b=3*p),[p],True,True)
    assert n==dict(a=1.,b=3.) and loss.item()==4
    loss.backward()
    assert p.grad.item()==4


def main():
    test_weights()
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for i in range(12):
            f=sample(i,5,2+i%4,False)
            f['qm_Z']=np.array([6,7,1,8,16])
            f['qm_coords']=np.array([[0.,0.,0.],[1.38+i*.005,0.,0.],[1.5,1.,0.],[0.,1.4,0.],[0.,3.5,0.]])
            f['mm_coords'][0]=[10,10,10]
            f['mm_Q'][0]=0.2
            f['mm_coords'][1]=[2,2,2]
            np.savez(d/f'{i}.npz',**f)
        for name,(_,_,flex) in MODELS.items():
            cfg=yaml.safe_load((root/'examples'/f'trainer_{name}.yaml').read_text())
            validate_config('trainer',cfg)
            assert cfg['trainer']['mode']==('trainer-flexv4' if flex else 'trainer-staticv4')
            out=d/name
            cfg['input']=str(d/'*.npz')
            cfg['trainer'].update(out_dir=str(out),epochs=1,device='cpu',batch_size=3,
                                  gradient_norm_interval=10,adaptive_balance=True,torch_num_threads=1)
            check=resolve_config(cfg,flex)
            with contextlib.redirect_stdout(io.StringIO()):
                (b_training_flex if flex else b_training).run(cfg)
            row=json.loads((out/'spatial_metrics.jsonl').read_text())
            assert row['train_gradient_norms'][0]['norms']['qm_grad']>0
            metrics=json.loads((out/'test_metrics.json').read_text())['spatial']
            for k in ['qm_grad/Z7','qm_grad/Z16','mm_grad/near','mm_grad/far']:
                assert metrics[k]['components']>0 and np.isfinite(metrics[k]["rmse"]), (name,metrics)
            if not flex:
                assert (out/'model_script.pt').exists()
            print('PASS',name,flush=True)

if __name__=='__main__':
    main()
