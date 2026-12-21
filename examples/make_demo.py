"""Generate a tiny synthetic CPU training dataset and config (not physical chemistry)."""
from pathlib import Path
import argparse
import numpy as np
import yaml


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture',type=lambda x: x.replace('_','-') if x.startswith('dpmm') else x,choices=['dpmm','dpmm-flex','eie-egnn','eie-egnn-flex','eie-egnn-v04','eie-egnn-v04-flex'],default='eie-egnn-flex')
    p.add_argument('--directory',type=Path,default=Path('demo_data'))
    args=p.parse_args()
    d=args.directory.resolve(); d.mkdir(parents=True,exist_ok=True)
    flex=args.architecture.endswith('-flex');egnn=args.architecture.startswith('eie-egnn')
    rng=np.random.default_rng(42)
    frames=[]
    for i in range(20):
        nq=3+i%3 if flex else 3;nm=i%5 if flex else 4
        z=np.resize([6,1,8],nq)
        x=rng.normal(size=(nq,3));r=rng.normal(size=(nm,3))+4
        q=rng.uniform(-.4,.4,size=nm)
        # Conservative synthetic distance-based delta target.
        dif=x[:,None]-x[None,:];dist=np.sqrt((dif**2).sum(-1)+.5)
        dqq=dif/dist[...,None];off=~np.eye(nq,dtype=bool)
        delta=.02*dist[off].sum()/2
        gx=.02*(dqq*off[...,None]).sum(1)
        dr=x[:,None]-r[None,:];rr=np.sqrt((dr**2).sum(-1)+.5)
        delta+=.01*(q[None,:]/rr).sum()
        gpair=-.01*q[None,:,None]*dr/rr[...,None]**3
        gx+=gpair.sum(1);gm=-gpair.sum(0)
        f=d/f'frame_{i:03d}.npz';np.savez(f,E_high=np.array([-1000+delta]),E_low=np.array([-1000.]),N_qm=np.array([nq]),N_mm=np.array([nm]),qm_idx=np.arange(nq)+1,qm_Z=z,qm_Q=np.zeros(nq),qm_coords=x,qm_grad_high=gx,qm_grad_low=np.zeros_like(gx),mm_idx=np.arange(nm)+nq+1,mm_Q=q,mm_coords=r,mm_type=np.ones(nm),mm_grad_high=gm,mm_grad_low=np.zeros_like(gm));frames.append(str(f))
    m={'architecture':args.architecture,'n_types':3,'fitting_net':{'neuron':[16,16]}}
    if egnn:m.update(descriptor=dict(Cs=16,Cv=4,n_layers=1,rc=6.,n_rbf=8,msg_hidden=[16],upd_hidden=[16],shared_message_mlp=True,smooth_message_cutoff=True),esp=dict(Cs_phi=4,phi_hidden=[8],E_gate_hidden=[8]),local_mm=dict(enabled=True,rc=4.5,n_rbf=4,hidden=[8]))
    else:m.update(descriptor=dict(neuron=[8,16],axis_neuron=4),esp=dict(neuron=[4,8],axis_neuron=2))
    cfg=dict(adapter='numpy_folder',input=frames,adapter_kwargs=dict(energy_mode='diff_demean',flex=flex,max_mm=None if flex else 4,energy_outlier=False,write_summary=False),model=m,trainer=dict(device='cpu',epochs=2,batch_size=4,torch_num_threads=1,out_dir=str(d/'run'),rot_aug=False,export_script=not flex),optim=dict(lr=.001,schedule='plateau'),losses={k:{'type':'mse','weight':1.} for k in ['energy','qm_grad','mm_grad']},weighting=dict(uncertainty=False))
    cfg['trainer']['mode']='trainer-flexv4' if flex else 'trainer-staticv4'
    if args.architecture.startswith('eie-egnn-v04'): m['md_stability']=dict(enabled=True,quintic_cutoff=True,repulsion=False,pair_readout=False)
    if flex:cfg['adapter_kwargs']['max_qm']=None
    config=d/'config.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False));print('Synthetic demo configuration:',config)
    print(f'mlp-qmmm "{config}" --strict-schema --check-config');print(f'mlp-qmmm "{config}"')

if __name__=='__main__':main()
