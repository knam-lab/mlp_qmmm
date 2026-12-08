"""CPU checks for independent input units and force conversion."""
import itertools, tempfile, json
from pathlib import Path
import numpy as np
from mlp_qmmm.a_input_types.numpy_folder import _normalize_frame, iter_numpy_frames, resolve_input_units
from mlp_qmmm.a_input_types.utils import HARTREE_TO_EV, KCALMOL_TO_EV, BOHR_TO_ANGSTROM
from mlp_qmmm._evaluation.config import resolve_config
from mlp_qmmm._evaluation.data import get_frames
from test_trainers import sample

def main():
    e={'ev':1.,'hartree':HARTREE_TO_EV,'kcal/mol':KCALMOL_TO_EV}
    r={'angstrom':1.,'bohr':BOHR_TO_ANGSTROM}
    raw=sample(1,3,3,False)
    for eu,ge,gr,cu,sign in itertools.product(e,e,r,r,['gradient','force']):
        f=_normalize_frame(raw,energy_unit=eu,gradient_unit=f'{ge}/{gr}',coordinate_unit=cu,input_gradient_type=sign)
        for key in ('E_high','E_low'):
            np.testing.assert_allclose(f[key],raw[key]*e[eu],rtol=1e-12); assert f[key].dtype==np.float64
        for key in ('qm_coords','mm_coords'): np.testing.assert_allclose(f[key],raw[key]*r[cu],rtol=1e-6)
        for key in ('qm_grad_high','qm_grad_low','mm_grad_high','mm_grad_low'): np.testing.assert_allclose(f[key],raw[key]*e[ge]/r[gr]*(-1 if sign=='force' else 1),rtol=1e-6)
        np.testing.assert_allclose(f['mm_Q'],raw['mm_Q'],rtol=1e-6)
    for legacy in ('ev','kcalmol','hartreeA','hartreeB'):
        a=_normalize_frame(raw,input_units=legacy); b=_normalize_frame(raw,**resolve_input_units(legacy))
        for key in a: np.testing.assert_array_equal(a[key],b[key])
    assert resolve_input_units('hartreeB',coordinate_unit='angstrom')['gradient_unit']=='hartree/bohr'
    for opts in ({'energy_unit':'bad'},{'gradient_unit':'hartree'},{'coordinate_unit':'meter'},{'input_gradient_type':'wrong'},{'input_units':'bad'}):
        try: resolve_input_units(**opts)
        except ValueError: pass
        else: raise AssertionError(opts)
    opts=dict(energy_unit='hartree',gradient_unit='hartree/bohr',coordinate_unit='angstrom',input_gradient_type='force')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); k=2.; q=.3; m=.9
        for i,x in enumerate((1.2,1.3,1.4)):
            f=sample(i,3,3,False); f['qm_coords'][0,0]=x; f['mm_coords'][1,0]=m; f['mm_Q'][1]=q
            E=.5*k*x*x+.5*q*m*m
            f['E_high']=np.array([E/HARTREE_TO_EV]); f['E_low']=np.array([.5*E/HARTREE_TO_EV])
            for a in ('qm','mm'):
                for b in ('high','low'): f[f'{a}_grad_{b}'][:]=0
            f['qm_grad_high'][0,0]=-k*x*BOHR_TO_ANGSTROM/HARTREE_TO_EV
            f['mm_grad_high'][1,0]=-q*m*BOHR_TO_ANGSTROM/HARTREE_TO_EV
            f['qm_grad_low']=.5*f['qm_grad_high']; f['mm_grad_low']=.5*f['mm_grad_high']
            np.savez(root/f'{i}.npz',**f)
        for flex in (False,True):
            common=dict(energy_mode='diff_demean',energy_outlier=False,flex=flex,max_mm=None if flex else 5,max_qm=None,**opts)
            a=list(iter_numpy_frames(root,workers=1,**common)); b=list(iter_numpy_frames(root,workers=2,**common))
            for i,(u,v) in enumerate(zip(a,b)):
                for key in u: np.testing.assert_array_equal(u[key],v[key])
                x=1.2+.1*i
                np.testing.assert_allclose(u['E_high']-u['E_low'],.5*(.5*k*x*x+.5*q*m*m),rtol=1e-12)
                np.testing.assert_allclose(u['qm_dgrad'][0,0],.5*k*x,rtol=1e-6)
                np.testing.assert_allclose(u['mm_dgrad'][1,0],.5*q*m,rtol=1e-6)
                np.testing.assert_allclose(u['mm_espgrad_d'][1,0],.5*m,rtol=1e-6)
                np.testing.assert_allclose(u['qm_coords'][0,0],x,rtol=1e-6)
            summary=json.loads((root/'parse_summary.json').read_text())['settings']; assert summary['energy_unit']=='hartree' and summary['coordinate_unit']=='angstrom' and summary['conversion_factors']['gradient_signed']<0
            c=resolve_config({'run_dir':str(root),'dataset':{'source':'external','path':str(root),'adapter_kwargs':{**opts,'max_mm':5}}})
            fs=get_frames(c,root,flex,{'mode':'diff_demean','reference_eV':0.,'scale_eV':1.},{})
            np.testing.assert_allclose(fs[0]['qm_dgrad'][0,0],1.2,rtol=1e-6)
        h=1e-4; x=1.2; delta=lambda x:.5*(.5*k*x*x+.5*q*m*m)
        np.testing.assert_allclose((delta(x+h)-delta(x-h))/(2*h),fs[0]['qm_dgrad'][0,0],rtol=1e-6)
    print('72 unit/sign combinations, legacy presets, invalid inputs, serial/parallel static/flex, delta/ESP gradients, summaries, external evaluation and analytic finite difference PASS')
if __name__=='__main__': main()
