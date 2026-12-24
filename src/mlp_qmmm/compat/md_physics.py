"""Conservative MD safeguards shared by the dense and packed E-GNN.

All physical quantities use eV, Angstrom, elementary charge. No force clipping.
The optional screened nuclear prior is for a full energy, not a delta target.
"""
from typing import Dict
import math
import torch
from torch import Tensor, nn

# Covalent radii in Angstrom, common biomolecular/metal elements. These are
# switch-length heuristics, not equilibrium bond lengths or fitted parameters.
_RADII = {1:.31, 2:.28, 3:1.28, 4:.96, 5:.84, 6:.76, 7:.71, 8:.66,
          9:.57, 10:.58, 11:1.66, 12:1.41, 13:1.21, 14:1.11, 15:1.07,
          16:1.05, 17:1.02, 18:1.06, 19:2.03, 20:1.76, 21:1.70,
          22:1.60, 23:1.53, 24:1.39, 25:1.39, 26:1.32, 27:1.26,
          28:1.24, 29:1.32, 30:1.22, 31:1.22, 32:1.20, 33:1.19,
          34:1.20, 35:1.20, 36:1.16, 42:1.54, 44:1.46, 46:1.39,
          47:1.45, 48:1.44, 53:1.39, 74:1.62, 78:1.36, 79:1.36, 80:1.32}


def positive(value, name: str, allow_zero: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise ValueError(f'{name} must be finite and {"nonnegative" if allow_zero else "positive"}')
    return v


def contact_rows(spec: str):
    """Z1 Z2 cutoff_A stiffness_eV_per_A2. Symmetric, no topology assumptions."""
    result = {}
    if spec.strip():
        for row in spec.split(';'):
            fields = row.split()
            if len(fields) != 4:
                raise ValueError('Each contact needs Z1 Z2 cutoff_A stiffness_eV_per_A2')
            pair = tuple(sorted(map(int, fields[:2])))
            if pair in result or any(z not in _RADII for z in pair):
                raise ValueError('Duplicate or unsupported contact species')
            result[pair] = (positive(fields[2], 'contact cutoff'), positive(fields[3], 'contact stiffness'))
    return result


def validate_contacts(o: dict):
    spec = o.get('contact_pairs', '')
    switches = contact_rows(o.get("core_switches", ""))
    for on, off in switches.values():
        if on >= off:
            raise ValueError("Core switches require 0 < full_A < zero_A")
    if switches or spec.strip() or o.get('pair_readout', False):
        if not o.get('enabled') or not o.get('repulsion', True):
            raise ValueError('Contact architecture requires MD conditioning and full nuclear repulsion')
        contact_rows(spec)


def options(cfg: dict) -> dict:
    m = cfg.get('model', {})
    o = dict(m.get('md_stability', {}) or {})
    validate_contacts(o)
    if not o.get('enabled', False):
        return {}
    d = m.get('descriptor', {}) or {}
    if not d.get('smooth_message_cutoff', False) or int(d.get('kmax', 0)) != 0:
        raise ValueError('MD stability requires descriptor.smooth_message_cutoff=true and kmax=0')
    if str(d.get('act', 'tanh')).lower() == 'relu':
        raise ValueError('MD stability requires a smooth activation (tanh or silu)')
    if not m.get('validate_inputs', True):
        raise ValueError('MD stability requires validate_inputs=true')
    return o


def coulomb_kernel(sq: Tensor, radius: float) -> tuple[Tensor, Tensor, Tensor]:
    """Return K, -2 dK/ds, 4 d²K/ds² (s=r²).

    A fourth-order Taylor polynomial in s/rc²-1 inside rc matches 1/r
    and four derivatives at rc. Outside rc Coulomb is EXACT. At r=0
    all three coefficients are finite. The third output is unused and zero in legacy mode. Field = B*r, dField/dr=B*I-C*rr.
    """
    if radius <= 0.0:
        inv = sq.clamp_min(1e-24).rsqrt()
        return inv, inv * inv * inv, torch.zeros_like(inv)
    a2 = radius * radius
    inv = torch.where(sq < a2, torch.full_like(sq, a2), sq).rsqrt()
    u = torch.where(sq < a2, 1.0 - sq/a2, torch.zeros_like(sq))
    k = (1.0 + u*(0.5 + u*(0.375 + u*(0.3125 + u*0.2734375))))/radius
    b = (1.0 + u*(1.5 + u*(1.875 + u*2.1875)))/(radius**3)
    c = (3.0 + u*(7.5 + u*13.125))/(radius**5)
    inside = sq < a2
    return torch.where(inside,k,inv), torch.where(inside,b,inv**3), torch.where(inside,c,3.0*inv**5)


def bound_vectors(v: Tensor, cap: float) -> Tensor:
    # Cartesian axis is penultimate in both layouts. Smooth radial map,
    # preserves equivariance and avoids singular norm derivatives at zero.
    if cap <= 0.0:
        return v
    return v * (1.0 + (v*v).sum(dim=-2, keepdim=True)/(cap*cap)).rsqrt()


def smooth_direction(d: Tensor, r: Tensor, eps: float) -> Tensor:
    if eps <= 0.0:
        return d / r.clamp_min(1e-12)[..., None]
    return d * ((d*d).sum(dim=-1, keepdim=True)+eps*eps).rsqrt()


class NuclearRepulsion(nn.Module):
    """Pairwise ZBL, switched to zero with a C2 quintic envelope.

    Call with (B,N,3) and a shared species-index vector. Packed model calls
    once per graph. Nonpersistent fixed buffers preserve old state_dict keys.
    """
    def __init__(self, cfg: dict, n_types: int, o: dict):
        super().__init__()
        self.enabled = bool(o.get('repulsion', True)) if o else False
        self.on = positive(o.get('repulsion_on', .55), 'repulsion_on')
        self.off = positive(o.get('repulsion_off', .75), 'repulsion_off')
        self.scale = positive(o.get('repulsion_scale', 1.0), 'repulsion_scale')
        if not self.on < self.off <= 1.0:
            raise ValueError('Require 0 < repulsion_on < repulsion_off <= 1')
        species = cfg.get('trainer', {}).get('species')
        z = torch.zeros(n_types)
        r = torch.zeros(n_types)
        if self.enabled:
            if not species or len(species) > n_types or len(set(species)) != len(species):
                raise ValueError('MD repulsion requires resolved trainer.species in exact index order')
            for i, elem in enumerate(species):
                if elem not in _RADII:
                    raise ValueError(f'No covalent switch radius for Z={elem}; extend the table or disable repulsion')
                z[i],r[i] = elem,_RADII[elem]
        self.register_buffer('z', z, persistent=False)
        self.register_buffer('radius', r, persistent=False)
        switches = contact_rows(o.get("core_switches", ""))
        self.custom_switch = bool(switches)
        radii = r[:,None] + r[None,:]
        limits = torch.stack([self.on*radii,self.off*radii],-1)
        for (a,b),(on,off) in switches.items():
            if not self.enabled or a not in species or b not in species:
                raise ValueError("Core overrides need active repulsion and matching species")
            i,j = list(species).index(a),list(species).index(b)
            limits[i,j] = limits[j,i] = torch.tensor([on,off])
        self.register_buffer('limits', limits, persistent=False)
        validate_contacts(o)
        rows = contact_rows(o.get('contact_pairs', ''))
        self.contacts = bool(rows)
        self.learn_pairs = bool(o.get('pair_readout', False))
        table = torch.zeros((n_types, n_types, 2), dtype=torch.float64)
        for (za, zb), params in rows.items():
            if za not in species or zb not in species:
                raise ValueError(f'Contact pair {za}, {zb} missing from trainer.species')
            ia, ib = list(species).index(za), list(species).index(zb)
            table[ia, ib] = table[ib, ia] = torch.tensor(params, dtype=table.dtype)
        self.register_buffer('walls', table, persistent=False)
        # One trainable radial function per unordered pair. Zero initialization
        # starts the residual at zero and preserves the initial core potential.
        bins = 24 if cfg.get("model",{}).get("architecture","").startswith(("egnn_v04","eie-egnn-v04","eie-egnn-v05")) else 16
        coeff = torch.zeros((n_types*(n_types+1)//2, bins)) if self.learn_pairs else torch.empty(0, 16)
        if self.learn_pairs:
            self.pair_coeff = nn.Parameter(coeff)
        else:
            self.register_buffer('pair_coeff', coeff, persistent=False)
        self.register_buffer('centers', torch.arange(1, bins+1, dtype=torch.float32)*(4./bins), persistent=False)

    def forward(self, x: Tensor, ch: Tensor) -> Tensor:
        if not self.enabled:
            return x.new_zeros((x.size(0),1))
        z = self.z[ch].type_as(x)
        rad = self.radius[ch].type_as(x)
        if bool((z <= 0).any()):
            raise ValueError('Unused species channel passed to nuclear repulsion')
        ij = torch.triu_indices(x.size(1),x.size(1),1,device=x.device)
        i,j = ij[0],ij[1]
        delta = x[:,i,:]-x[:,j,:]
        sq = (delta*delta).sum(dim=-1)
        if bool((sq < 1e-12).any()):
            raise ValueError('Overlapping QM nuclei (< 1e-6 Angstrom): abort, do not integrate')
        r = sq.sqrt()
        zi,zj = z[i],z[j]
        a = .46850/(zi.pow(.23)+zj.pow(.23))
        t = r/a
        screen = .1818*torch.exp(-3.2*t)+.5099*torch.exp(-.9423*t)+.2802*torch.exp(-.4029*t)+.02817*torch.exp(-.2016*t)
        radii = rad[i]+rad[j]
        if self.custom_switch:
            lim = self.limits[ch[i], ch[j]].type_as(x)
            u = ((r-lim[:,0])/(lim[:,1]-lim[:,0])).clamp(0.,1.)
        else:
            u = ((r-self.on*radii)/((self.off-self.on)*radii)).clamp(0.,1.)
        # Stable polynomial near u=1, exactly zero outside the switch.
        switch = (1.-u)**3*(1.+3.*u+6.*u*u)
        energy = self.scale*14.399645478*zi*zj*screen/r*switch
        if self.contacts:
            params = self.walls[ch[i], ch[j]].type_as(x)
            # C2 onset, asymptotically quadratic in compression.
            d = (params[:, 0] - r).clamp_min(0.)
            energy = energy + 0.5*params[:, 1]*d**3/(d+0.1)
        if self.learn_pairs:
            hi = torch.maximum(ch[i], ch[j])
            lo = torch.minimum(ch[i], ch[j])
            index = hi*(hi+1)//2 + lo
            weights = 0.25*torch.tanh(self.pair_coeff)[index].type_as(x)
            basis = torch.exp(-((r.unsqueeze(-1)-self.centers.type_as(x))/0.20)**2)
            v = (r/4.0).clamp(0., 1.)
            envelope = (1.-v)**3*(1.+3.*v+6.*v*v)
            energy = energy + envelope*(weights*basis).sum(-1)
        return energy.sum(dim=1, keepdim=True)


class QuinticCutoff(nn.Module):
    """C2 compact envelope, evaluated in factored form near the cutoff."""
    def __init__(self, rc: float):
        super().__init__()
        self.rc = positive(rc, "rc")

    def forward(self, r: Tensor) -> Tensor:
        t = (r / self.rc).clamp(0., 1.)
        return (1. - t)**3 * (1. + 3.*t + 6.*t*t)


class StretchPrior(nn.Module):
    """Optional fixed-topology upper walls. Input indices are one-based QM rows."""
    def __init__(self, spec: str):
        super().__init__()
        pairs = []
        parameters = []
        seen = set()
        if spec.strip():
            for row in spec.split(';'):
                fields = row.split()
                if len(fields) != 4:
                    raise ValueError('Each stretch pair requires i j onset_A k_eV_per_A2')
                i, j = sorted((int(fields[0]), int(fields[1])))
                if i < 1 or i == j or (i, j) in seen:
                    raise ValueError('Use distinct positive QM rows and unique stretch pairs')
                seen.add((i, j))
                pairs.append((i-1, j-1))
                parameters.append((positive(fields[2], 'onset'), positive(fields[3], 'k')))
        self.enabled = bool(pairs)
        self.register_buffer('pairs', torch.tensor(pairs, dtype=torch.long).reshape(-1, 2), persistent=False)
        self.register_buffer('params', torch.tensor(parameters, dtype=torch.float64).reshape(-1, 2), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        delta = x.index_select(1, self.pairs[:, 0]) - x.index_select(1, self.pairs[:, 1])
        distance = (delta*delta).sum(-1).clamp_min(1e-24).sqrt()
        params = self.params.type_as(x)
        excess = (distance - params[:, 0]).clamp_min(0.)
        return (0.5 * params[:, 1] * excess**3 / (excess + 0.1)).sum(1, keepdim=True)
