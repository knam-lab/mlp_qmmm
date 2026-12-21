import torch
from mlp_qmmm.b_nn_types.md_physics import NuclearRepulsion, contact_rows


def test_contact():
    cfg = {'trainer':{'species':[12,8]}}
    opts = dict(enabled=True, contact_pairs='8 8 2.30 20; 8 12 1.85 30', pair_readout=True)
    m = NuclearRepulsion(cfg,2,opts).double()
    for ch,rc in (([1,1],2.3),([0,1],1.85)):
        z = torch.tensor(ch)
        x = torch.zeros(3,2,3,dtype=torch.double)
        x[:,1,0] = torch.tensor([rc-.1,rc,rc+.1],dtype=x.dtype)
        x.requires_grad_()
        e = m(x,z)
        g = torch.autograd.grad(e.sum(),x,create_graph=True)[0]
        h = torch.autograd.grad(g[:,1,0].sum(),x)[0]
        assert e[0]>0 and g[0,1,0]<0
        assert not any(t[1:].count_nonzero() for t in (e,g,h))
        torch.testing.assert_close(g[:,0],-g[:,1])
        torch.testing.assert_close(e,m(x,z.flip(0)))
    for spec in ('8 8 2.3 -1','8 12 2 3;12 8 2 3','8 8 nan 3'):
        try:
            contact_rows(spec)
        except ValueError:
            continue
        raise AssertionError(spec)


if __name__=='__main__':
    test_contact()
    print('PASS O-O and Mg-O compression, C2 onset, symmetry and invalid parameters')
