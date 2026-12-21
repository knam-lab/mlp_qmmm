"""Round-trip actual run metadata through the offline training page and trainer."""
from test_trainers import sample,b_training,b_training_flex
from pathlib import Path
from tempfile import TemporaryDirectory
import os,json,yaml,numpy as np
from playwright.sync_api import sync_playwright
from mlp_qmmm.core.schema import validate_config


def main():
    root=Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as td,sync_playwright() as pw:
        d=Path(td)
        for i in range(12):
            for key in ('A','B'):
                np.savez(d/f'{key}{i}.npz',**sample(i+(20 if key=='B' else 0),4,3,False))
        c=yaml.safe_load((root/'examples/trainer_eie-egnn-v04.yaml').read_text())
        c['trainer'].update(device='cpu',epochs=1,out_dir=str(d/'source'))
        c['input']=str(d/'A*.npz')
        b_training.run(c)
        b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'),args=['--no-sandbox'])
        p=b.new_page()
        errors=[]
        p.on('pageerror',lambda ex:errors.append(str(ex)))
        p.set_content((root/'web/standalone.html').read_text())
        def get():
            assert not errors,errors
            assert p.locator('#status').inner_text()=='Ready to export',p.locator('#messages').inner_text()
            x=yaml.safe_load(p.locator('#yaml').inner_text())
            validate_config('trainer',x)
            return x
        p.locator('#run-file').set_input_files(str(d/'source/run.json'))
        p.wait_for_timeout(350)
        for mode in ['resume','script','transfer']:
            p.locator('#workflow').select_option(mode)
            if mode=='transfer':
                p.locator('#input-path').fill(str(d/'B*.npz'))
                p.locator('#tuner').select_option('qlora')
            p.locator('[id="trainer.epochs"]').fill('2')
            x=get()
            b_training.run(x)
            print('PASS studio',mode)
        p.locator('#reset').click()
        p.locator('[id="model.architecture"]').select_option('egnn')
        p.get_by_role('button',name='Use legacy v0.3 architecture and trainer').click()
        x=get()
        assert x['trainer']['mode']=='trainer-static' and not x['model'].get('md_stability')
        p.locator('[id="model.architecture"]').select_option('egnn_v04_flex')
        p.get_by_role('button',name='+ Use multiple systems').click()
        for i,k in enumerate(('A','B')):
            p.locator('#system-'+str(i)+'-input').fill(str(d/f'{k}*.npz'))
        p.locator('[id="trainer.cleanup_only"]').check()
        p.locator('[id="trainer.out_dir"]').fill(str(d/'data'))
        x=get()
        b_training_flex.run(x)
        assert len(list((d/'data/clean').glob('*/*.npz')))==24
        print('PASS studio legacy and multisystem cleanup')
if __name__=='__main__':main()
