"""Optional browser contract test: pip install playwright; playwright install chromium.
Can set CHROMIUM_EXECUTABLE to use a system Chromium installation.
Tests standalone DOM, generated YAML, and backend schema/runtime config contract.
"""
from pathlib import Path
import json
import os
import tempfile
import yaml
from jsonschema import Draft202012Validator
from playwright.sync_api import sync_playwright
from mlp_qmmm.trainer_utils import resolve_config

ROOT=Path(__file__).resolve().parents[1]
SCHEMA=json.loads((ROOT/'src/mlp_qmmm/trainer_config_schema.json').read_text())


def main():
    Draft202012Validator.check_schema(SCHEMA)
    assert SCHEMA==json.loads((ROOT/'web/schema.json').read_text())
    validator=Draft202012Validator(SCHEMA)
    checked=0
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),headless=True,args=['--no-sandbox'])
        page=b.new_page(viewport={'width':1440,'height':1000});errors=[]
        page.on('pageerror',lambda err:errors.append(str(err)))
        # No navigation/network is needed: run the exact standalone HTML in Chromium.
        page.set_content((ROOT/'web/standalone.html').read_text())
        def check():
            nonlocal checked
            assert page.locator('#status').inner_text()=='Ready to export',page.locator('#messages').inner_text()
            text=page.locator('#yaml').inner_text();cfg=yaml.safe_load(text)
            validator.validate(cfg)
            flex=cfg['model']['architecture'].endswith('-flex')
            resolve_config(cfg,flex);checked+=1
            return cfg,text
        cfg,_=check()
        assert set(cfg['losses']) == {'energy','qm_grad','mm_grad'}
        assert cfg['model']['architecture']=='eie-egnn-v04' and cfg['adapter_kwargs']['energy_mode']=='high_demean'
        assert cfg['model']['md_stability']['enabled'] and cfg['model']['md_stability']['repulsion']
        assert cfg['model']['md_stability']['quintic_cutoff']
        assert cfg['trainer']['batch_size']==1 and cfg['optim']['lr']==0.0003
        assert cfg['trainer']['mode']=='trainer-staticv4' and cfg['adapter_kwargs']['max_mm'] is None
        page.locator('[id="trainer.mode"]').select_option('trainer-static')
        assert 'mm_tail_fraction' not in check()[0]['trainer']
        page.locator('[id="trainer.mode"]').select_option('trainer-staticv4')
        assert check()[0]['trainer']['mm_tail_fraction']==.1
        page.locator('#reset').click()
        for arch in ('dpmm','dpmm_flex','egnn','egnn_flex','egnn_v04','egnn_v04_flex'):
            page.locator('[id="model.architecture"]').select_option(arch)
            for mode in ('high_demean','diff_demean','diff_zscore'):
                page.locator('[id="adapter_kwargs.energy_mode"]').select_option(mode)
                page.locator('#input-path').fill('./custom/*.npz')
                page.locator('[id="adapter_kwargs.gradient_unit"]').select_option('hartree/bohr')
                page.locator('[id="adapter_kwargs.input_gradient_type"]').select_option('force')
                page.locator('#recommended').click()
                cfg,_=check()
                assert cfg['input']=='./custom/*.npz' and cfg['adapter_kwargs']['energy_mode']==mode
                assert cfg['adapter_kwargs']['gradient_unit']=='hartree/bohr' and cfg['adapter_kwargs']['input_gradient_type']=='force'
                assert cfg['trainer']['amp']=='off' and cfg['trainer']['grad_clip']==5.0
                assert cfg['trainer']['export_script']==(not arch.endswith('_flex'))
                assert cfg['losses']['qm_grad']['weight']==10.0 and cfg['losses']['mm_grad']['weight']==10.0
                if arch.startswith('egnn_v04'):
                    assert cfg['model']['descriptor']['n_rbf']==32
                    assert cfg['trainer']['qm_tail_fraction']==0.2
                if arch.startswith('egnn'):
                    assert cfg['model']['md_stability']['enabled'] and cfg['model']['md_stability']['repulsion']==(mode=='high_demean')
                    assert cfg['optim']['lr']==0.0003
                else:
                    assert 'md_stability' not in cfg['model'] and cfg['optim']['lr']==0.0005
                    assert cfg['model']['descriptor']['neuron']==[25,50,100]
        page.locator('#reset').click();check()
        page.locator('#loss-enable-mm_esp').check()
        assert 'mm_esp' in check()[0]['losses']
        page.locator('#loss-enable-mm_esp').uncheck()
        page.locator('#workflow').select_option('resume')
        page.locator('[id="trainer.resume_from"]').fill('runs/old/last.pt')
        cfg,_=check(); assert cfg['trainer']['resume_from']=='runs/old/last.pt' and page.locator('#recommended').is_disabled()
        page.locator('[id="trainer.resume_from"]').fill('')
        page.locator('#workflow').select_option('transfer')
        page.locator('[id="trainer.pretrained_from"]').fill('runs/old/ckpt.pt')
        cfg,_=check(); assert cfg['trainer']['pretrained_from']=='runs/old/ckpt.pt'
        page.locator('[id="trainer.pretrained_from"]').fill('')
        for tuner in ('head','lora','qlora','full'):
            page.locator('#tuner').select_option(tuner)
            page.locator('[id="trainer.pretrained_from"]').fill('runs/old/ckpt.pt')
            assert check()[0]['trainer']['finetuner']==tuner
        page.locator('#reset').click()
        for key,value in [('energy_unit','hartree'),('gradient_unit','hartree/bohr'),('coordinate_unit','angstrom'),('input_gradient_type','force')]:
            page.locator(f'[id="adapter_kwargs.{key}"]').select_option(value)
        cfg,_=check(); assert cfg['adapter_kwargs']['gradient_unit']=='hartree/bohr' and cfg['adapter_kwargs']['coordinate_unit']=='angstrom' and cfg['adapter_kwargs']['input_gradient_type']=='force'
        assert 'input_units' not in cfg['adapter_kwargs']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'legacy.json'; old=json.loads(json.dumps(cfg))
            for key in ('energy_unit','gradient_unit','coordinate_unit'): old['adapter_kwargs'].pop(key)
            old['adapter_kwargs']['input_units']='hartreeB'; path.write_text(json.dumps(old)); page.locator('#load-json').set_input_files(str(path)); page.wait_for_timeout(200)
            migrated,_=check(); assert migrated['adapter_kwargs']['coordinate_unit']=='bohr' and migrated['adapter_kwargs']['gradient_unit']=='hartree/bohr' and migrated['adapter_kwargs']['energy_unit']=='hartree'
        for arch in ('dpmm','dpmm_flex','egnn','egnn_flex','egnn_v04','egnn_v04_flex'):
            page.locator('[id="model.architecture"]').select_option(arch)
            for adapter in ('numpy_folder','charmmmndo97mts'):
                page.locator('[id="adapter"]').select_option(adapter)
                for mode in ('diff','diff_demean','diff_divmean','diff_zscore','high','high_demean','low','low_demean'):
                    page.locator('[id="adapter_kwargs.energy_mode"]').select_option(mode)
                    check()
        page.locator('[id="adapter"]').select_option('numpy_folder')
        page.locator('[id="adapter_kwargs.energy_mode"]').select_option('diff_zscore')
        for sched in ('plateau','exponential','mixed','onecycle','warmup_cosine','exponential_restart','none'):
            page.locator('[id="optim.schedule"]').select_option(sched);check()
            page.locator('[id="optim.schedule"]').select_option('exponential_restart')
            restart_lr = page.locator('[id="optim.exponential_restart.restart_lr"]')
            if not restart_lr.is_visible():
                restart_lr.locator('xpath=ancestor::details[1]/summary').click()
            restart_lr.fill('0.0004')
        page.locator('[id="optim.exponential_restart.patience"]').fill('12')
        cfg,_=check()
        assert cfg['optim']['exponential_restart']['restart_lr']==.0004
        assert cfg['optim']['exponential_restart']['patience']==12
        page.locator('[id="optim.exponential_restart.min_lr"]').fill('1')
        assert page.locator('#download').is_disabled()
        page.locator('[id="optim.exponential_restart.min_lr"]').fill('0.000001')
        check()
        page.locator('[id="optim.schedule"]').select_option('none')
        assert 'exponential_restart' not in check()[0]['optim']
        page.locator('[id="optim.lr"]').fill('0.0000001');cfg,text=check();assert cfg['optim']['lr']==1e-7
        page.locator('[id="trainer.batch_size"]').fill('0');assert page.locator('#download').is_disabled()
        page.locator('[id="trainer.batch_size"]').fill('16');check()
        page.locator('#input-path').fill('');assert page.locator('#download').is_disabled()
        page.locator('#input-path').fill('./some path/*.npz\n./other/*.npz');cfg,text=check();assert len(cfg['input'])==2
        # Capture the actual download Blob without filesystem navigation.
        page.evaluate("""() => {window.savedBlobs=[]; const make=URL.createObjectURL.bind(URL); URL.createObjectURL=(blob)=>{window.savedBlobs.push(blob); return make(blob)}; HTMLAnchorElement.prototype.click=function(){};}""")
        page.locator('#download').click();assert yaml.safe_load(page.evaluate('window.savedBlobs.at(-1).text()'))==cfg
        page.locator('#save-json').click();assert json.loads(page.evaluate('window.savedBlobs.at(-1).text()'))==cfg
        # JSON round trip through the upload input.
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.json';path.write_text(json.dumps(cfg));page.locator('#load-json').set_input_files(str(path));page.wait_for_timeout(200);loaded,_=check();assert loaded==cfg
        page.locator('#reset').click();check()
        assert not page.locator('#multisystem-json').count()
        page.locator('[id="trainer.cleanup_only"]').check()
        assert check()[0]['trainer']['cleanup_only']
        page.locator('[id="model.architecture"]').select_option('egnn_v04_flex')
        page.get_by_role('button',name='+ Use multiple systems').click()
        page.locator('#system-0-input').fill('DIR_A/*.npz')
        assert check()[0]['datasets'][0]['input']=='DIR_A/*.npz'
        page.get_by_text('Advanced multisystem JSON').click()
        page.get_by_role('button',name='Load multisystem example').click()
        cfg,_=check(); assert len(cfg['datasets'])==2 and cfg['energy_normalization']['method']=='atomic_reference' and cfg['storage']['backend']=='sharded'
        page.locator('#multisystem-json').fill('bad json');assert page.locator('#download').is_disabled()
        page.locator('#multisystem-json').fill('');check()
        if os.environ.get('WEB_PREVIEW'):
            page.screenshot(path=os.environ['WEB_PREVIEW'])
        page.set_viewport_size({'width':390,'height':844});assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth+1')
        assert not errors,errors
        b.close()
    print(f'Browser + backend configuration contract: {checked} configurations PASS; invalid inputs, YAML/JSON export, JSON import, responsive layout PASS')


if __name__=='__main__':main()
