"""CPU regression checks for the two self-contained E-GNN modules.
Run: python test_egnn_equivalence.py
Optional previous version: python test_egnn_equivalence.py --baseline egnn_baseline
"""
import argparse, importlib.util, itertools, math
from pathlib import Path
import torch
from mlp_qmmm.b_nn_types.painn_mm import PAiNNMMEquivariant as Static
from mlp_qmmm.b_nn_types.painn_mm_flex import PAiNNMMEquivariantFlex as Flex

KEYS=('energy','qm_grad','mm_grad','mm_esp','mm_espgrad_d')

def cfg(**updates):
    model={'n_types':4,'descriptor':{'Cs':12,'Cv':5,'n_layers':2,'rc':3.0,'n_rbf':6,'msg_hidden':[16,16],'upd_hidden':[12,12]},'esp':{'Cs_phi':5,'phi_hidden':[8],'E_gate_hidden':[8]},'fitting_net':{'neuron':[16,16]}}
    for k,v in updates.items(): model[k].update(v) if k in model else model.update({k:v})
    return {'model':model}

def frames(dtype):
    g=torch.Generator().manual_seed(17)
    fs=[]
    for nq,nm in [(4,5),(3,0),(1,2),(5,7)]:
        x=torch.randn(nq,3,generator=g,dtype=dtype)*0.65
        y=torch.randn(nm,3,generator=g,dtype=dtype)+torch.tensor([2.,1.,1.],dtype=dtype)
        z=torch.randint(0,4,(nq,),generator=g); q=torch.randn(nm,generator=g,dtype=dtype)*0.2
        mask=torch.ones(nm,dtype=dtype)
        if nm>0: mask[-1]=0; y[-1]=x[0]
        fs.append((x,z,y,q,mask))
    return fs

def static_args(f):
    return tuple(t.clone().unsqueeze(0) for t in f)

def pack(fs):
    return tuple(torch.cat([f[k] for f in fs]).clone() for k in range(5))+(torch.cat([torch.full((len(f[0]),),i,dtype=torch.long) for i,f in enumerate(fs)]),torch.cat([torch.full((len(f[2]),),i,dtype=torch.long) for i,f in enumerate(fs)]),len(fs))

def close(a,b,rtol,atol):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    torch.testing.assert_close(a,b,rtol=rtol,atol=atol)
    return (a-b).abs().max().item() if a.numel() else 0.

def loss(d):
    return sum(d[k].square().sum() for k in KEYS)

def compare(conf,dtype,base=None):
    torch.manual_seed(1)
    s=Static(conf).to(dtype); f=Flex(conf).to(dtype); f.load_state_dict(s.state_dict(),strict=True)
    fs=frames(dtype)
    rtol,atol=(2e-8,2e-9) if dtype==torch.float64 else (3e-4,3e-5)
    ds=[s(*static_args(x)) for x in fs]; df=f(*pack(fs))
    err={k:close(torch.cat([d[k] if k=='energy' else d[k].squeeze(0) for d in ds]),df[k],rtol,atol) for k in KEYS}
    sum(loss(d) for d in ds).backward(); loss(df).backward()
    pe=0.
    for (a,p),(b,q) in zip(s.named_parameters(),f.named_parameters()):
        assert a==b,(a,b)
        pg=torch.zeros_like(p) if p.grad is None else p.grad
        qg=torch.zeros_like(q) if q.grad is None else q.grad
        pe=max(pe,close(pg,qg,rtol*10,atol*10))
    err['parameter_grad']=pe
    if base is not None:
        old=base(conf).to(dtype); old.load_state_dict(s.state_dict(),strict=True)
        for src,d in zip(fs,ds):
            orig=old(*static_args(src))
            for k in KEYS: close(orig[k],d[k],rtol,atol)
    return err

def load_baseline(p):
    spec=importlib.util.spec_from_file_location('old_static',p/'painn_mm.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod.PAiNNMMEquivariant

def symmetry():
    conf=cfg(descriptor={'smooth_message_cutoff':True,'shared_message_mlp':True},local_mm={'enabled':True,'charge_channels':'split'},field_gradient={'enabled':True})
    m=Flex(conf).double().eval(); fs=frames(torch.float64); args=pack(fs)
    out=m(*args)
    rot,_=torch.linalg.qr(torch.randn(3,3,dtype=torch.float64)); rot[:,0]*=-1 if torch.det(rot)>0 else 1
    qp=torch.randperm(len(args[0])); mp=torch.randperm(len(args[2])); t=torch.tensor([1.,-2.,3.],dtype=torch.float64)
    x,z,y,q,mask,qb,mb,n=args
    d=m((x[qp]@rot+t),z[qp],(y[mp]@rot+t),q[mp],mask[mp],qb[qp],mb[mp],n)
    for k in ('energy',): close(out[k],d[k],1e-8,1e-9)
    close(out['qm_grad'][qp]@rot,d['qm_grad'],1e-8,1e-9)
    for k in ('mm_grad','mm_espgrad_d'): close(out[k][mp]@rot,d[k],1e-8,1e-9)
    close(out['mm_esp'][mp],d['mm_esp'],1e-8,1e-9)
    # Central finite differences on fresh leaves, fixed graph away from cutoff.
    for idx,k,ix in [(0,'qm_grad',(0,0)),(2,'mm_grad',(0,1)),(3,'mm_esp',(0,))]:
        e=[]
        for sign in (-1,1):
            aa=[a.detach().clone() if isinstance(a,torch.Tensor) else a for a in args]; aa[idx][ix]+=sign*1e-5
            e.append(m(*aa)['energy'].sum().item())
        assert abs((e[1]-e[0])/2e-5-out[k][ix].item())<2e-7
    # Graph isolation and optional paths on a truly empty MM batch.
    conf=cfg(esp={'use_phi':False,'use_E':False},local_mm={'enabled':True},field_gradient={'enabled':True})
    m=Flex(conf).double().eval(); f=fs[1]; d=m(*pack([f])); assert torch.isfinite(d['energy']).all() and d['mm_grad'].numel()==0

def cutoff():
    conf=cfg(descriptor={'smooth_message_cutoff':True,'rc':3.,'n_layers':2},esp={'use_phi':False,'use_E':False})
    m=Static(conf).double().eval()
    def at(r):
        x=torch.tensor([[[0.,0,0],[r,0,0]]],dtype=torch.float64)
        return m(x,torch.tensor([0,1]),torch.empty(1,0,3,dtype=torch.float64),torch.empty(1,0,dtype=torch.float64),torch.empty(1,0,dtype=torch.float64))
    a,b=at(3-1e-6),at(3+1e-6)
    close(a['energy'],b['energy'],1e-7,1e-8); close(a['qm_grad'],b['qm_grad'],1e-6,1e-6)

def test_optional_charge_derivative():
    model = Flex(cfg()).double()
    sample = frames(torch.float64)
    complete = model(*pack(sample))
    reduced = model(*pack(sample), compute_mm_esp=False)
    assert reduced.keys() == complete.keys() - {"mm_esp"}
    for key in reduced:
        torch.testing.assert_close(reduced[key], complete[key])
    params = tuple(model.parameters())
    def force_loss(out):
        return sum(out[k].square().sum() for k in ("energy", "qm_grad", "mm_grad"))
    full_grad = torch.autograd.grad(force_loss(complete), params, allow_unused=True)
    fast_grad = torch.autograd.grad(force_loss(reduced), params, allow_unused=True)
    for full, fast in zip(full_grad, fast_grad):
        torch.testing.assert_close(full, fast)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--baseline',type=Path); a=p.parse_args(); torch.set_num_threads(1)
    test_optional_charge_derivative()
    base=load_baseline(a.baseline) if a.baseline else None
    print('legacy-compatible defaults FP64',compare(cfg(),torch.float64,base)); print('legacy-compatible defaults FP32',compare(cfg(),torch.float32,base))
    for fact,shared,smooth in itertools.product((False,True),repeat=3):
        compare(cfg(descriptor={'factorized_messages':fact,'shared_message_mlp':shared,'smooth_message_cutoff':smooth}),torch.float64)
    for phi,E,inject,norm in itertools.product((False,True),repeat=4):
        compare(cfg(esp={'use_phi':phi,'use_E':E,'inject_E_into_v':inject,'add_E_norm_to_s':norm}),torch.float64)
    for rb in ('gaussian','bessel'):
        for local,field in itertools.product((False,True),repeat=2):
            conf=cfg(descriptor={'radial_basis':rb,'kmax':2,'smooth_message_cutoff':True,'shared_message_mlp':True},local_mm={'enabled':local,'radial_basis':rb,'charge_channels':'split'},field_gradient={'enabled':field},fitting_net={'extra_invariants':{'use_v_norm':True,'use_v_sum_norm':True,'use_v2':True},'extra_esp_features':{'add_phi_feat':True,'add_E_norm':True,'add_vsum_dot_Ehat':True}})
            err=compare(conf,torch.float64)
            sm=torch.jit.script(Static(conf).double().eval()); sm(*static_args(frames(torch.float64)[0]))
    print('all architecture combinations and static TorchScript passed')
    print('enriched shared smooth FP32',compare(cfg(descriptor={'shared_message_mlp':True,'smooth_message_cutoff':True},local_mm={'enabled':True},field_gradient={'enabled':True}),torch.float32))
    symmetry(); cutoff(); print('symmetry, finite differences, empty environment, smooth cutoff passed')
    # Full original default widths (not reduced synthetic test configuration).
    print('full default widths FP64',compare({},torch.float64,base))

if __name__=='__main__': main()
