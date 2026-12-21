"""Run the executable regression suites from an installed or source checkout."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--browser',action='store_true',help='Also run both Playwright suites')
    args=p.parse_args()
    env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
    env.setdefault('OMP_NUM_THREADS','1');env.setdefault('MKL_NUM_THREADS','1')
    tests=['test_lr_restart.py','test_lr_restart_integration.py','test_agent.py','test_transfer.py','test_spatial.py','test_split_v04.py','test_contact_v04.py','test_numpy_units.py','test_trainers.py','test_restart.py','test_multisystem.py','test_egnn_equivalence.py','test_md_stability.py','test_md_training.py','test_evaluator.py','test_boundaries.py']
    if args.browser:tests+=['test_web.py','test_testing_web.py','test_studio_restart.py']
    for test in tests:
        print(f'\n=== {test} ===',flush=True)
        subprocess.run([sys.executable,str(ROOT/'tests'/test)],cwd=ROOT,env=env,check=True)
    print(f'All {len(tests)} regression scripts passed.',flush=True)

if __name__=='__main__':main()
