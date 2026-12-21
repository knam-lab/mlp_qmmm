"""Small synthetic full-energy training and physical export test."""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from test_trainers import sample, b_training


def main():
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / 'examples/trainer_eie-egnn.yaml').read_text())
    cfg["model"]["md_stability"]["contact_pairs"]="8 8 2.30 20; 8 12 1.85 30"
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for i in range(12):
            frame = sample(i, 3, 3, False)
            frame['qm_Z'] = np.array([12,8,8])
            frame['qm_coords'] = np.array([[0.,0.,0.],[1.76+i*.02,0.,0.],[0.45,1.78,0.]])
            np.savez(d / f'{i:02}.npz', **frame)
        cfg['input'] = str(d / '*.npz')
        cfg['adapter_kwargs']['max_mm'] = 5
        cfg['trainer'].update(device='cpu', epochs=2, out_dir=str(d/'run'), torch_num_threads=1)

        b_training.run(cfg)
        meta = json.loads((d/'run/model_md_io.json').read_text())
        assert meta['md_stability']['pair_readout'] and meta['md_stability']['contact_pairs']
        model = torch.jit.load(str(d/'run/model_md.pt'))
        assert any(
            'pair_coeff' in k and v.abs().max().item()>0 for k,v in model.named_parameters())
        result = model(torch.tensor(frame['qm_coords']).float()[None], torch.tensor([[1,0,0]]),
                       torch.tensor(frame['mm_coords']).float()[None], torch.tensor(frame['mm_Q']).float()[None],
                       torch.ones(1,3))
        assert all(torch.isfinite(t).all() for t in result.values())
        print('PASS synthetic MD training, metadata and reloaded model_md.pt')


if __name__ == '__main__':
    main()
