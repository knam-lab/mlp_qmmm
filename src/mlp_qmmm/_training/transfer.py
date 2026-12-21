"""Fine-tuning transforms. Serialized inference weights are ordinary dense tensors."""
from pathlib import Path
import hashlib
import json
import math
import torch
from torch import nn
from torch.nn.utils import parametrize

# Normal quantiles with an exact zero. One floating scale per 64 entries.
NF4 = [-1.,-.6961928,-.5250731,-.3949175,-.2844414,-.1847734,-.09105,0.,
       .0795803,.1609302,.2461123,.3379152,.4407098,.562617,.7229568,1.]


class Adapter(nn.Module):
    def __init__(self, w, rank, alpha, quantized):
        super().__init__()
        self.shape = tuple(w.shape)
        self.mult = alpha/rank
        self.quantized = quantized
        self.a = nn.Parameter(w.new_empty(*w.shape[:-2],rank,w.shape[-1]))
        self.b = nn.Parameter(w.new_zeros(*w.shape[:-1],rank))
        nn.init.uniform_(self.a,-1/math.sqrt(w.shape[-1]),1/math.sqrt(w.shape[-1]))
        if quantized:
            self.register_buffer('book',w.new_tensor(NF4))
            flat = nn.functional.pad(w.detach().flatten(),(0,(-w.numel())%64)).view(-1,64)
            self.register_buffer('scale',flat.abs().amax(1,keepdim=True).clamp_min(1e-20))
            codes = torch.bucketize(flat/self.scale,(self.book[1:]+self.book[:-1])/2).byte()
            self.register_buffer('packed',codes[:,::2] | (codes[:,1::2]<<4))

    def forward(self, base):
        if self.quantized:
            indices = torch.stack((self.packed & 15,self.packed >> 4),-1).reshape(-1,64)
            base = (self.book[indices.long()]*self.scale).flatten()[:math.prod(self.shape)].view(self.shape)
        return base + (self.b @ self.a)*self.mult


def apply(model, t):
    method = t.get('finetuner','full')
    if method == 'full':
        return
    model.requires_grad_(False)
    if method == 'head':
        for name, param in model.named_parameters():
            if name.split('.')[0] in {'fitting','intrinsic_fit','fitting_net'}:
                param.requires_grad_(True)
    elif method in ('lora','qlora'):
        rank = t.get('rank',8)
        for layer in list(model.modules()):
            w = layer._parameters.get('weight')
            if w is None or w.ndim not in (2,3) or isinstance(layer,nn.Embedding) or min(w.shape[-2:])<=rank:
                continue
            adapter = Adapter(w,rank,float(t.get('alpha',2*rank)),method=='qlora')
            parametrize.register_parametrization(layer,'weight',adapter,unsafe=True)
            if adapter.quantized:
                # No redundant full precision frozen matrix in the training module.
                layer.parametrizations.weight.original = nn.Parameter(w.new_empty(0),requires_grad=False)
    else:
        raise ValueError('Unknown finetuner')
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError('No eligible trainable parameters. Reduce adapter rank or use full fine-tuning.')


@torch.no_grad()
def merged(model):
    state={k:v for k,v in model.state_dict().items() if 'parametrizations.weight.' not in k}
    for path,layer in model.named_modules():
        if parametrize.is_parametrized(layer,'weight'):
            state[path+'.weight']=layer.weight.detach()
    return state


def digest(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def load(path,t):
    from .restart import read_checkpoint
    if t.get('source_format','checkpoint')=='checkpoint':
        return read_checkpoint(path)
    if not (path.parent/'run.json').is_file():
        raise ValueError("TorchScript needs the matching run.json. Earlier runs can use the original checkpoint.")
    info=json.loads((path.parent/'run.json').read_text())
    if info['scripts'].get(path.name)!=digest(path):
        raise ValueError('Script does not match run.json')
    module=torch.jit.load(str(path),map_location='cpu')
    if getattr(module,'physical_md_export',False):
        module=module.model
    return dict(cfg=info['resolved'],energy_normalization=info['energy_normalization'],
                data_sha256=info['data_sha256'],split_indices=info['split_indices'],
                model_state=module.state_dict())
