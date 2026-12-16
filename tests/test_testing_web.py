from pathlib import Path
import yaml
from playwright.sync_api import sync_playwright
from mlp_qmmm.c_testing import resolve_config
import os
ROOT=Path(__file__).resolve().parents[1]
def main():
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),headless=True,args=['--no-sandbox']);page=b.new_page(viewport={'width':1440,'height':1000});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content((ROOT/'web/testing/index.html').read_text()); count=0
        def check():
            nonlocal count
            assert page.locator('#status').inner_text()=='Ready to export',page.locator('#message').inner_text()
            c=yaml.safe_load(page.locator('#yaml').inner_text());resolve_config(c);count+=1;return c
        check();page.locator('[id="dataset.source"]').select_option('external');assert page.locator('#download').is_disabled();page.locator('[id="dataset.path"]').fill('./one/*.npz\n./two/*.npz')
        for a in ['numpy_folder','charmmmndo97mts']:
            page.locator('[id="dataset.adapter"]').select_option(a)
            for m in ['both','component','magnitude']:
                page.locator('[id="vector_mode"]').select_option(m);check()
        page.locator('[id="batch_size"]').fill('0');assert page.locator('#download').is_disabled();page.locator('[id="batch_size"]').fill('4');check()
        page.locator('[id="dataset.path"]').fill('');page.locator('[id="dataset.adapter"]').select_option('numpy_folder');page.locator('[id="dataset.datasets"]').fill('[{"name":"A","input":"./a/*.npz"}]');assert check()['dataset']['datasets'][0]['name']=='A'
        page.locator('[id="dataset.datasets"]').fill('');page.locator('[id="dataset.path"]').fill('./a/*.npz');page.locator('[id="dataset.system_id"]').fill('A');page.locator('[id="dataset.formal_charge"]').fill('-2');assert check()['dataset']['formal_charge']==-2
        page.locator('#reset').click();check();page.evaluate('''() => {window.blobs=[];const old=URL.createObjectURL.bind(URL);URL.createObjectURL=b=>{window.blobs.push(b);return old(b)};HTMLAnchorElement.prototype.click=function(){}}''');page.locator('#download').click();assert yaml.safe_load(page.evaluate('window.blobs.at(-1).text()'))==check()
        if os.environ.get('TESTER_PREVIEW'):page.screenshot(path=os.environ['TESTER_PREVIEW'])
        page.set_viewport_size({'width':390,'height':844});assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth+1');assert not errors,errors;b.close()
    print(f'{count} browser configurations validated; download and responsive layout PASS')
if __name__=='__main__':main()
