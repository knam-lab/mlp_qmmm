"""Test package boundaries, schema drift and versioned run-artifact discovery."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import yaml

from mlp_qmmm.core.manifest import load_manifest, artifact_path
from mlp_qmmm.core.schema import schema
from mlp_qmmm._training.config import config_defaults
from mlp_qmmm.c_testing import run

ROOT = Path(__file__).resolve().parents[1]


def assert_raises(exc, call, text):
    try:
        call()
    except exc as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError(f'Expected {exc.__name__}: {text}')


def test_dependencies():
    for entry, forbidden in [('c_testing', 'mlp_qmmm._training'), ('b_training', 'mlp_qmmm._evaluation'), ('b_training_flex', 'mlp_qmmm._evaluation')]:
        subprocess.run([sys.executable, '-c', f'import mlp_qmmm.{entry}; import sys; assert not any(n.startswith({forbidden!r}) for n in sys.modules)'], check=True)
    # Compare explicitly declared schema defaults to Python defaults. Some
    # settings intentionally depend on layout, hardware or user-selected model.
    def check(node, value):
        for k, v in value.items():
            prop = node.get('properties', {}).get(k, {})
            if isinstance(v, dict) and v and 'properties' in prop:
                check(prop, v)
            elif 'default' in prop:
                assert prop['default'] == v, (k, prop['default'], v)
    check(schema('trainer'), config_defaults(False))
    subprocess.run([sys.executable, str(ROOT/'tools/build_web.py'), '--check'], check=True)


def test_artifacts():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        d=tmp/'demo'
        subprocess.run([sys.executable,str(ROOT/'examples/make_demo.py'),'--architecture','dpmm_flex','--directory',str(d)],check=True,stdout=subprocess.DEVNULL)
        cfg=yaml.safe_load((d/'config.yaml').read_text()); cfg['trainer']['save_path']=str(d/'run'/'weights'/'custom-best.pt')
        (d/'config.yaml').write_text(yaml.safe_dump(cfg))
        subprocess.run([sys.executable,'-m','mlp_qmmm',str(d/'config.yaml')],check=True,stdout=subprocess.DEVNULL)
        old=d/'run'; new=tmp/'relocated'; shutil.move(old,new)
        m=load_manifest(new); assert m['artifacts']['best_checkpoint']=='weights/custom-best.pt'; assert m['status']=='complete'
        assert artifact_path(new,m,'best_checkpoint').is_file()
        settings=dict(run_dir=str(new),device='cpu',units='ev',model_source='checkpoint',plots={'enabled':False},symmetry={'enabled':False},benchmark={'enabled':False})
        result=run(settings); assert result['model_file']==str(new/'weights/custom-best.pt')
        # Overwriting a recognized evaluation removes previous optional outputs.
        assert (new/'evaluation/predictions_test.npz').is_file()
        result=run({**settings,'overwrite':True,'export':{'predictions':False,'per_frame':False}})
        assert not (new/'evaluation/predictions_test.npz').exists()
        assert not (new/'evaluation/per_frame_metrics.csv').exists()
        # A stale file must not override an explicit missing artifact.
        manifest_path=new/'run_manifest.json'; m['artifacts']['test_data']=None; manifest_path.write_text(json.dumps(m))
        assert_raises(FileNotFoundError,lambda:run({**settings,'output_dir':str(tmp/'missing')}),'Saved test data unavailable')
        m['artifacts']['test_data']='test_data.npz';m['status']='training';manifest_path.write_text(json.dumps(m))
        assert_raises(ValueError,lambda:run({**settings,'output_dir':str(tmp/'incomplete')}),'not complete')
        m['status']='complete';manifest_path.write_text(json.dumps(m))
        assert_raises(ValueError,lambda:run({**settings,'normalization':{'mode':'diff_demean','reference_eV':1.,'scale_eV':1.},'output_dir':str(tmp/'conflict')}),'normalization sources disagree')
        # A pre-manifest run remains readable through conventional artifact names.
        manifest_path.unlink(); shutil.copyfile(new/'weights/custom-best.pt',new/'ckpt.pt')
        legacy=run({**settings,'output_dir':str(tmp/'legacy')}); assert legacy['frames']==result['frames']
        assert_raises(ValueError,lambda:run({**settings,'output_dir':str(new),'overwrite':True}),'separate evaluation directory')
    print('Manifest, relocation, custom checkpoint, incomplete-run guard, normalization consistency, legacy fallback and output safety PASS')

if __name__=='__main__':
    test_dependencies()
    test_artifacts()
