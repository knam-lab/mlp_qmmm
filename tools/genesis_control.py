"""Generate the control file for the five-input physical GENESIS bridge."""
import argparse
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--n-qm',required=True,type=int,help='Actual count including link H')
    p.add_argument('--max-mm',required=True,type=int)
    a=p.parse_args()
    meta=json.loads((a.run/'model_md_io.json').read_text())
    z=meta['species_z_ordered']
    if min(a.n_qm,a.max_mm)<1 or not z or len(z)!=len(set(z)) or any(not isinstance(i,int) or not 1<=i<=118 for i in z):
        p.error('invalid counts or vocabulary')
    if meta['layout']!='dense' or meta['energy_unit']!='eV' or meta['gradient_unit']!='eV/angstrom' or not (a.run/'model_md.pt').is_file():
        p.error('Expected dense physical export')
    if not meta['surface'].startswith('high'):
        p.error('This direct-deployment helper requires a high-level full-energy target')
    path=a.run/'model_ctrl.txt'
    with path.open('x') as f:
        f.write(f'n_qm {a.n_qm}\nmax_mm {a.max_mm}\nn_types {len(z)}\nspecies_z_ordered '+ ' '.join(map(str,z))+'\n')
    print(path)

if __name__=='__main__':
    main()
