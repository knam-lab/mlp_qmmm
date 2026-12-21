"""End-to-end evaluation smoke tests using the actual training CLI."""
import subprocess, sys, tempfile, json
from pathlib import Path
import numpy as np
import yaml
from mlp_qmmm.c_testing import run
import torch
ROOT=Path(__file__).resolve().parents[1]
def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        for arch in ('dpmm','eie-egnn','dpmm-flex','eie-egnn-flex','eie-egnn-v04','eie-egnn-v04-flex'):
            d=Path(tmp)/arch
            subprocess.run([sys.executable,str(ROOT/'examples/make_demo.py'),'--architecture',arch,'--directory',str(d)],check=True,stdout=subprocess.DEVNULL)
            cfg=yaml.safe_load((d/'config.yaml').read_text());cfg['adapter_kwargs']['energy_mode']='diff_zscore';(d/'config.yaml').write_text(yaml.safe_dump(cfg))
            subprocess.run([sys.executable,'-m','mlp_qmmm',str(d/'config.yaml')],check=True,stdout=subprocess.DEVNULL)
            base=dict(run_dir=str(d/'run'),device='cpu',units='ev',batch_size=2,plots={'enabled':False},benchmark={'enabled':False},symmetry={'frames':1})
            res=run(base);ref=json.loads((d/'run/test_metrics.json').read_text())['per_key_rmse']
            for r in res['metrics']:
                if r['representation'] in ('scalar','component'):
                    metric='frame_equal_RMSE' if r['key'].startswith('mm_') else 'RMSE'
                    assert np.isclose(r[metric],ref[r['key']],rtol=5e-5,atol=1e-6),(r,ref)
            alt=run({**base,'output_dir':str(d/'checkpoint_eval'),'model_source':'checkpoint','batch_size':1,'symmetry':{'enabled':False}})
            for r,s in zip(res['metrics'],alt['metrics']):
                if r['RMSE'] is not None: assert np.isclose(r['RMSE'],s['RMSE'],rtol=5e-5,atol=1e-6)
            ext=run({**base,'output_dir':str(d/'external_eval'),'dataset':{'source':'external','path':cfg['input'][:3]},'symmetry':{'enabled':False}});assert ext['frames']==3
            if not arch.endswith('-flex'):
                script=run({**base,'output_dir':str(d/'script_eval'),'model_source':'torchscript','symmetry':{'enabled':False}})
                for r,s in zip(res['metrics'],script['metrics']):
                    if r['RMSE'] is not None:assert np.isclose(r['RMSE'],s['RMSE'],rtol=5e-5,atol=1e-6)
            print('PASS',arch,flush=True)
if __name__=='__main__':main()
