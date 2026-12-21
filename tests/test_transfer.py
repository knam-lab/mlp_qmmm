"""Synthetic full/partial transfer, restart, dense export and cleanup."""
from tempfile import TemporaryDirectory
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
import json
from test_trainers import sample,cfg_for,b_training,b_training_flex


def main():
    with TemporaryDirectory() as root:
        d=Path(root)
        files=[]
        for i in range(12):
            path=d/f'{i:02}.npz'
            np.savez(path,**sample(i,4,4,False))
            files.append(path)
        for name,flex in [('egnn',False),('dpmm',False),('egnn_flex',True),('dpmm_flex',True),('egnn_v04',False),('egnn_v04_flex',True)]:
            run=b_training_flex.run if flex else b_training.run
            base=d/name
            c=cfg_for(name,files,base,mode='high_demean')
            if name.startswith('egnn_v04'):
                c['model']['md_stability']=dict(enabled=True,quintic_cutoff=True,repulsion=False,pair_readout=False)
            c['trainer'].update(epochs=1,mode='trainer-flexv4' if flex else 'trainer-staticv4')
            run(c)
            for method in ('head','full','lora','qlora'):
                t=deepcopy(c)
                output=d/(name+method)
                script=not flex and method in ('lora','full')
                src=base/('model_script.pt' if script else 'ckpt.pt')
                t['trainer'].update(pretrained_from=str(src),out_dir=str(output),finetuner=method,
                            source_format='script' if script else 'checkpoint',rank=2,preserve_split=True)
                t['optim'].update(algorithm='adamw')
                run(t)
                if not flex:
                    s=torch.jit.load(str(output/'model_script.pt'))
                    for k,v in torch.load(output/'model_state.pt',weights_only=True).items():
                        torch.testing.assert_close(s.state_dict()[k],v)
                t['trainer'].update(out_dir=str(output)+'-resume',pretrained_from=None,resume_from=str(output/'last.pt'),epochs=2)
                run(t)
                print('PASS',name,method,flush=True)
            if name=='egnn':
                x=deepcopy(c)
                x['trainer'].update(cleanup_only=True,device='cuda',out_dir=str(d/'cleaned'))
                run(x)
                clean=d/'cleaned/clean'
                assert len(json.loads((clean/'manifest.json').read_text())['frames'])==12
                x['trainer'].update(cleanup_only=False,device='cpu',out_dir=str(d/'reloaded'),epochs=2)
                x['input']=str(clean/'system_000/*.npz')
                x['optim'].update(schedule='warmup_cosine',warmup_epochs=1)
                run(x)
                x['trainer'].update(out_dir=str(d/'bad'),seed=1,pretrained_from=str(base/'ckpt.pt'),preserve_split=True)
                try: run(x)
                except ValueError as exc: assert 'split' in str(exc) or 'dataset' in str(exc)
                else: raise AssertionError('unsafe split reuse')
if __name__=='__main__':
    main()
