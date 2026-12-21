"""Optional reference-labelled finite-displacement loss for static v0.4."""
import numpy as np
import torch


class ReferenceScans:
    def __init__(self, path, species, curvature, repulsion):
        self.curvature = curvature
        self.repulsion = repulsion
        with np.load(path, allow_pickle=False) as f:
            z = f['qm_Z']
            if z.ndim != 1 or not np.issubdtype(z.dtype, np.integer):
                raise ValueError('scan qm_Z must be an integer vector')
            self.z = torch.tensor([species.index(v) for v in z],dtype=torch.long)
            self.data = [torch.tensor(f[k], dtype=torch.float32) for k in
                         ('qm_coords','qm_grad','mm_coords','mm_Q')]
        x,g,y,q = self.data
        if x.ndim != 4 or x.shape[1:] != (2,len(z),3) or x.shape != g.shape or not len(x):
            raise ValueError('scan qm_coords and qm_grad need [scans,2,n_qm,3]')
        if q.ndim != 2 or y.shape != (*q.shape,3) or len(q) != len(x):
            raise ValueError('scan mm_coords and mm_Q need [scans,n_mm,3] and [scans,n_mm]')
        if any(not torch.isfinite(a).all() for a in self.data):
            raise ValueError('nonfinite scan labels or inputs')
        if ((x[:,1]-x[:,0]).flatten(1).norm(dim=1)<1e-4).any():
            raise ValueError('scan endpoints too close')

    def loss(self,model,device):
        # One uniformly sampled labelled pair per optimizer update.
        i = int(torch.randint(len(self.data[0]),(1,)))
        x,g,y,q = [a[i].to(device) for a in self.data]
        v = x[1]-x[0]
        length = v.norm()
        direction = v/length
        pred = model(x.clone(),self.z.to(device).expand(2,-1),y.repeat(2,1,1),
                     q.repeat(2,1),torch.ones_like(q).repeat(2,1))['qm_grad']
        ref = -(g*direction).sum((1,2))
        force = -(pred*direction).sum((1,2))
        # Secant error in projected energy curvature. No positivity assumption.
        curv = ((force.diff()-ref.diff())/length).square().mean()
        # Endpoint zero must be the compressed side. Penalize deficient outward force
        # only where the reference itself confirms a positive outward response.
        rep = torch.where(ref[0]>0,(ref[0]-force[0]).relu().square(),0.)
        return self.curvature*curv+self.repulsion*rep
