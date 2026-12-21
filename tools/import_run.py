"""Pair trusted older training artifacts with a new run.json without modifying the source."""
import argparse
from pathlib import Path
import shutil
import torch
import yaml
from mlp_qmmm._training.restart import read_checkpoint
from mlp_qmmm._training.transfer import digest
from mlp_qmmm.core.artifacts import write_json
from mlp_qmmm.core.contracts import migrate_model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('best',type=Path,help='Path to the original best training checkpoint')
    parser.add_argument('destination',type=Path,help='New folder for the metadata and verified scripts')
    args=parser.parse_args()
    path=args.best.resolve()
    old=read_checkpoint(path)
    if not old.get('data_sha256') or not old.get('split_indices'):
        parser.error('This checkpoint lacks a dataset digest or exact split indices.')
    cfg=old['cfg']
    root=path.parent
    raw=root/'config_input.yml'
    config=yaml.safe_load(raw.read_text()) if raw.exists() else cfg.copy()
    migrate_model(config['model'])
    scripts={}
    for name in ['model_script.pt','model_md.pt']:
        file=root/name
        if not file.is_file():
            continue
        model=torch.jit.load(str(file),map_location='cpu')
        if getattr(model,'physical_md_export',False):
            model=model.model
        state=model.state_dict()
        for k,v in old['model_state'].items():
            if k not in state or not torch.equal(v,state[k]):
                parser.error(f'{name} differs from checkpoint at {k}')
        scripts[name]=digest(file)
    dest=args.destination.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    for name in scripts:
        shutil.copyfile(root/name,dest/name)
    last=root/'last.pt'
    write_json(dest/'run.json',dict(format='mlp-qmmm-transfer-1',config=config,resolved=cfg,
        scripts=scripts,best_path=str(path),last_path=str(last if last.exists() else path),
        split_indices=old['split_indices'],data_sha256=old['data_sha256'],
        energy_normalization=old['energy_normalization'],best_epoch=old['epoch'],script_dir=str(dest)))
    print(dest/'run.json')
if __name__=='__main__':
    main()
