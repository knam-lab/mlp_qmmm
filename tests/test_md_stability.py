"""Numerical regression of the opt-in MD-conditioned architecture."""
import tempfile
from pathlib import Path
import torch
from test_egnn_equivalence import cfg, frames, static_args, pack, close
from mlp_qmmm.b_nn_types.painn_mm import PAiNNMMEquivariant as Static
from mlp_qmmm.b_nn_types.painn_mm_flex import PAiNNMMEquivariantFlex as Flex
from mlp_qmmm.b_nn_types.md_physics import coulomb_kernel, NuclearRepulsion


def config():
    c=cfg(descriptor={'smooth_message_cutoff':True,'shared_message_mlp':True},local_mm={'enabled':True,'quintic_cutoff':True},field_gradient={'enabled':True})
    c['trainer']={'species':[1,6,8,15]}
    c['model']['md_stability']={'enabled':True}
    return c


def test_kernel():
    # Derivatives wrt squared distance: includes zero and both sides of switch.
    s=torch.tensor([0.,.001,.63,.64,.65,1.,4.],dtype=torch.float64,requires_grad=True)
    k,b,c=coulomb_kernel(s,.8)
    d=torch.autograd.grad(k.sum(),s,create_graph=True)[0]
    dd=torch.autograd.grad(d.sum(),s)[0]
    close(-2*d,b,1e-10,1e-10); close(4*dd,c,1e-10,1e-10)
    close(k[s>=.64],s[s>=.64].rsqrt(),1e-10,1e-10)
    print('PASS compact kernel value and first/second derivatives')


def test_repulsion():
    c=config(); p=NuclearRepulsion(c,4,c['model']['md_stability']).double()
    z=torch.tensor([3,2]); e=[]
    for r in [.15,.3,.6,1.,1.5,2.]:
        x=torch.tensor([[[0.,0.,0.],[r,0.,0.]]],dtype=torch.float64,requires_grad=True)
        y=p(x,z); g=torch.autograd.grad(y.sum(),x)[0]
        assert g[0,1,0] <= 1e-10
        assert torch.isfinite(g).all();e.append(y.item())
    assert e[0]>e[1]>e[2]>e[3]>e[4]==e[5]==0.
    assert e[0]>1000.
    print('PASS P-O repulsive wall (prior alone, eV):', e)


def test_models(pair=False):
    torch.manual_seed(11)
    c=config()
    if pair:
        c['model']['md_stability'].update(pair_readout=True,contact_pairs='6 8 2.3 20; 8 8 2.3 20')
    s=Static(c).double(); f=Flex(c).double()
    if pair:
        with torch.no_grad():
            s.repulsion.pair_coeff.normal_()
    f.load_state_dict(s.state_dict(),strict=True)
    fs=frames(torch.float64)
    keys=('energy','qm_grad','mm_grad','mm_esp','mm_espgrad_d')
    ds=[s(*static_args(x)) for x in fs]; df=f(*pack(fs))
    for k in keys:
        close(torch.cat([d[k] if k=='energy' else d[k].squeeze(0) for d in ds]),df[k],2e-8,2e-8)
    # Second derivatives wrt trainable weights; compare both implementations.
    sum(sum(d[k].square().sum() for k in keys) for d in ds).backward()
    sum(df[k].square().sum() for k in keys).backward()
    for (n,p),(m,q) in zip(s.named_parameters(),f.named_parameters()):
        assert n==m
        close(p.grad if p.grad is not None else torch.zeros_like(p),q.grad if q.grad is not None else torch.zeros_like(q),2e-6,2e-6)
    s.eval(); f.eval()
    x,z,y,q,mask=fs[0]; ref=s(*static_args(fs[0])); R,_=torch.linalg.qr(torch.randn(3,3,dtype=x.dtype)); shift=torch.tensor([4.,-1.,.5],dtype=x.dtype)
    rot=s(*static_args((x@R+shift,z,y@R+shift,q,mask)))
    close(ref['energy'],rot['energy'],1e-8,1e-8);close(ref['qm_grad']@R,rot['qm_grad'],1e-8,1e-8);close(ref['mm_grad']@R,rot['mm_grad'],1e-8,1e-8)
    perm=torch.randperm(len(x)); mp=torch.randperm(len(y)); d=s(*static_args((x[perm],z[perm],y[mp],q[mp],mask[mp])))
    close(ref['energy'],d['energy'],1e-8,1e-8);close(ref['qm_grad'][:,perm],d['qm_grad'],1e-8,1e-8);close(ref['mm_grad'][:,mp],d['mm_grad'],1e-8,1e-8)
    for idx, key, ix in [(0,'qm_grad',(0,0)),(2,'mm_grad',(0,1)),(3,'mm_esp',(0,))]:
        vals=[]
        for sign in (-1,1):
            inp=[a.detach().clone() for a in fs[0]];inp[idx][ix]+=sign*1e-5; vals.append(s(*static_args(inp))['energy'].item())
        close(torch.tensor((vals[1]-vals[0])/2e-5,dtype=x.dtype),ref[key][(0,)+ix],1e-6,1e-5)
    close(ref['mm_grad'],ref['mm_espgrad_d']*q[None,:,None],1e-10,1e-10)
    # Real, nonzero-charge QM-MM overlap with regularized Coulomb features.
    xx=torch.tensor([[0.,0.,0.],[1.5,0.,0.]],dtype=x.dtype); yy=xx[:1].clone(); qq=torch.tensor([.8],dtype=x.dtype)
    a=(xx,torch.tensor([3,2]),yy,qq,torch.ones_like(qq))
    overlap=s(*static_args(a)); assert all(torch.isfinite(v).all() for v in overlap.values())
    # Padded MM entries must contribute neither energy nor gradients.
    pad=(x,z,torch.cat([y,torch.full((3,3),float('nan'),dtype=x.dtype)]),torch.cat([q,torch.full((3,),float('nan'),dtype=x.dtype)]),torch.cat([mask,torch.zeros(3,dtype=x.dtype)]))
    padded=s(*static_args(pad));close(padded['energy'],ref['energy'],1e-10,1e-10);close(padded['qm_grad'],ref['qm_grad'],1e-10,1e-10);assert torch.count_nonzero(padded['mm_grad'][:,-3:])==0
    # Saved/loaded static TorchScript matches eager, with same five arguments.
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'model.pt';torch.jit.script(s).save(str(p));m=torch.jit.load(str(p));out=m(*static_args(fs[0]));
        for k in keys:close(ref[k],out[k],1e-10,1e-10)
    from mlp_qmmm.b_nn_types.md_export import PhysicalMDExport
    md=torch.jit.script(PhysicalMDExport(s,2.5)); scaled=md(*static_args(fs[0]))
    for k in keys:close(scaled[k],ref[k]*2.5,1e-10,1e-10)
    print('PASS dense/packed, second derivatives, rotations, permutations, FD, MM overlap/padding, TorchScript, physical-unit export')


def test_stretch_and_cutoff():
    from mlp_qmmm.b_nn_types.md_physics import StretchPrior, QuinticCutoff
    r = torch.tensor([1.99999999, 2., 2.1], dtype=torch.float64, requires_grad=True)
    y = QuinticCutoff(2.)(r)
    dy = torch.autograd.grad(y.sum(), r, create_graph=True)[0]
    ddy = torch.autograd.grad(dy.sum(), r)[0]
    assert max(v.abs().max() for v in (y,dy,ddy)) < 1e-6
    for invalid in ('0 1 1 1', '1 2 1 1;2 1 1 1', '1 2 1 nan'):
        try:
            StretchPrior(invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    spec = '1 2 1.5 8'
    wall = StretchPrior(spec)
    x = torch.zeros(3,2,3,dtype=torch.float64)
    x[:,1,0] = torch.tensor([1.,1.5,2.])
    x.requires_grad_()
    energy = wall(x)
    grad = torch.autograd.grad(energy.sum(), x)[0]
    assert not energy[:2].any() and not grad[:2].any()
    assert grad[2,1,0] > 0 and not grad.sum(1).any()
    dx = torch.zeros_like(x)
    dx[2,1,0] = 1e-5
    close(((wall(x+dx)-wall(x-dx))/2e-5).flatten(),grad[:,1,0],1e-8,1e-8)
    cfg = config()
    model = Static(cfg).double().eval()
    cfg['model']['md_stability']['stretch_pairs'] = spec
    guarded = Static(cfg).double().eval()
    guarded.load_state_dict(model.state_dict())
    args = static_args((x[2].detach(),torch.tensor([1,2]),torch.ones(1,3,dtype=x.dtype),
                        torch.tensor([.3],dtype=x.dtype),torch.ones(1,dtype=x.dtype)))
    base = model(*args)
    out = torch.jit.script(guarded)(*args)
    close(out['energy']-base['energy'],energy[2:],1e-9,1e-9)
    close(out['qm_grad']-base['qm_grad'],grad[2:],1e-9,1e-9)
    print('PASS C2 envelope and conservative static stretch term including scripted gradients')


def test_pair_models():
    test_models(True)


def main():
    torch.set_num_threads(1);test_kernel();test_repulsion();test_stretch_and_cutoff();test_models();test_pair_models()
if __name__=='__main__':main()
