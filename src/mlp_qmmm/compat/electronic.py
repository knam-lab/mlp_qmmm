"""Graph-local electronic response and optional metal donor interactions."""
from typing import List, Tuple, Optional
import torch
from torch import Tensor, nn


class Electronic(nn.Module):
    def __init__(self, dim, opts, species=None):
        super().__init__()
        o = opts
        self.register_buffer('state', torch.tensor([float(o['formal_charge']), float(o['multiplicity']-1)]))
        self.spin = o['spin_embedding']
        self.charge = o['charge_embedding']
        self.predict = o['predict_charge']
        self.weighted = o['projection'] == 'learned'
        self.feedback = o['charge_feedback']
        self.coord = o['coordination']
        self.mode = o.get('coordination_mode','explicit') if self.coord else 'off'
        self.reference = float(o.get('reference_cn',0))
        if self.mode == 'automatic' and not species:
            raise ValueError("Resolve trainer.species before automatic coordination")
        role = [1 if z in o.get('center_species',[]) else 2 if z in o.get('ligand_species',[]) else 0
                for z in (species or [])]
        self.register_buffer('type_roles',torch.tensor(role,dtype=torch.long),persistent=False)
        self.radial = o['radial']
        self.angular = o['angular']
        self.cn = o['continuous_cn']
        self.polar = o['coord_charge']
        self.radius = float(o['radius'])
        self.cut = float(o['cutoff'])
        self.register_buffer('central',torch.tensor([c['center_id'] for c in o['centers']],dtype=torch.long))
        self.register_buffer('counts',torch.tensor([c['coordination_number'] for c in o['centers']],dtype=torch.long))
        self.register_buffer('donors',torch.tensor([j for c in o['centers'] for j in c['ligand_ids']],dtype=torch.long))
        self.register_buffer('sizes',torch.tensor([len(c['ligand_ids']) for c in o['centers']],dtype=torch.long))
        self.register_buffer('grid',torch.linspace(0., self.cut, o['bins']))
        width = o['hidden']
        def head(n, k):
            return nn.Sequential(nn.Linear(n,width), nn.SiLU(), nn.Linear(width,k))
        self.state_net = head(dim+2,dim) if self.charge or self.spin else None
        self.atomic = head(dim,2) if self.predict else None
        self.response = head(dim+1,1) if self.feedback else None
        self.ligand = head(2*dim+o['bins']+6,1) if self.coord else None

    def embed(self,h:Tensor,state:Optional[Tensor]=None)->Tensor:
        if self.state_net is None:
            return h
        st=self.state if state is None else state
        s=torch.stack([st[...,0]*float(self.charge),st[...,1]*float(self.spin)],-1)
        return h+self.state_net(torch.cat([h,s+torch.zeros_like(h[..., :1])],-1))

    def _site(self, x:Tensor, h:Tensor, q:Tensor, c:Tensor, j:Tensor,
              reference:float)->Tensor:
        # x [batch, atom, 3]. All listed candidates are retained through the
        # smooth cutoff. First and second angular moments need O(donors) space.
        r0=x.index_select(1,c)
        d=x.index_select(1,j)-r0
        r=(d.square().sum(-1)+1.e-12).sqrt()
        t=((r-self.radius)/(self.cut-self.radius)).clamp(0.,1.)
        switch=(1-t)**3*(1+3*t+6*t*t)
        zero=torch.zeros_like(r)
        count, first, second=zero,zero,zero
        if self.cn or self.angular:
            occ=switch/(1+(r/self.radius)**8)
            if self.cn:
                count=occ.sum(1,keepdim=True).expand_as(r)
            if self.angular:
                u=d/r.unsqueeze(-1)
                # Subtract the diagonal explicitly, including the norm regularizer.
                w=u*occ.unsqueeze(-1)
                diag=u.square().sum(-1)
                first=(u*w.sum(1,keepdim=True)).sum(-1)-diag*occ
                moment=torch.bmm(u.transpose(1,2),w)
                second=(torch.bmm(u,moment)*u).sum(-1)-diag.square()*occ
        extra=torch.stack([count, count-reference*float(self.cn),first,second,
                           q.index_select(1,c).expand_as(r)*float(self.polar),
                           q.index_select(1,j)*float(self.polar)],-1)
        if self.radial:
            basis=torch.exp(-((r.unsqueeze(-1)-self.grid)*(self.grid.numel()/self.cut))**2)
        else:
            basis=r.new_zeros((r.size(0),r.size(1),self.grid.numel()))
        hj=h.index_select(1,j)
        features=torch.cat([h.index_select(1,c).expand_as(hj),hj,basis,extra],-1)
        if self.ligand is None:
            return zero.sum(1)
        return (switch*self.ligand(features).squeeze(-1)).sum(1)

    def dense(self,x:Tensor,h:Tensor,ids:Tensor,types:Tensor,
              state:Optional[Tensor]=None, roles:Optional[Tensor]=None)->Tuple[Tensor,Tensor]:
        # Normalize each capped graph independently, including link H.
        q=torch.zeros_like(x[:,:,0])
        e=x.new_zeros((x.size(0),))
        if self.atomic is not None:
            a=self.atomic(h)
            raw=a[:,:,0]
            w=torch.softmax(a[:,:,1],1) if self.weighted else torch.ones_like(raw)/raw.size(1)
            total=self.state[0] if state is None else state[:,0:1]
            q=raw+w*(total-raw.sum(1,keepdim=True))
            if not bool(torch.isfinite(q).all()):
                raise ValueError('Nonfinite atomic charges')
            if self.response is not None:
                e=(self.response(torch.cat([h,q.unsqueeze(-1)],-1))-
                   self.response(torch.cat([h,torch.zeros_like(q).unsqueeze(-1)],-1))).sum((1,2))
        if self.ligand is None:
            return q,e
        if self.mode=="automatic":
            role=self.type_roles[types]
            centers=torch.nonzero(role==1).flatten()
            donors=torch.nonzero(role==2).flatten()
            if donors.numel()>0:
                for k in range(centers.numel()):
                    e=e+self._site(x,h,q,centers[k:k+1],donors,self.reference)
        elif self.mode=="local":
            if roles is None:
                raise ValueError("local coordination requires qm_coord_role")
            if roles.shape!=q.shape or not bool(((roles==0)|(roles==1)|(roles==2)).all()):
                raise ValueError("Expected role 0, 1 or 2 at every QM atom")
            terms=torch.jit.annotate(List[Tensor],[])
            for b in range(x.size(0)):
                centers=torch.nonzero(roles[b]==1).flatten()
                donors=torch.nonzero(roles[b]==2).flatten()
                part=e[b:b+1]
                if donors.numel()>0:
                    for k in range(centers.numel()):
                        part=part+self._site(x[b:b+1],h[b:b+1],q[b:b+1],centers[k:k+1],donors,self.reference)
                terms.append(part)
            e=torch.cat(terms)
        else:
            start=0
            for k in range(self.central.numel()):
                stop=start+int(self.sizes[k])
                requested=torch.cat([self.central[k:k+1],self.donors[start:stop]])
                match=requested[:,None]==ids[None,:]
                if not bool((match.sum(1)==1).all()):
                    raise ValueError('Missing or ambiguous center/ligand qm_idx')
                pos=match.long().argmax(1)
                start=stop
                e=e+self._site(x,h,q,pos[:1],pos[1:],float(self.counts[k]))
        return q,e

    def forward(self,x:Tensor,h:Tensor,ids:Tensor,types:Tensor,
                state:Optional[Tensor]=None,roles:Optional[Tensor]=None)->Tuple[Tensor,Tensor]:
        q,e=self.dense(x.unsqueeze(0),h.unsqueeze(0),ids,types,
                       None if state is None else state.unsqueeze(0),
                       None if roles is None else roles.unsqueeze(0))
        return q[0],e[0]
