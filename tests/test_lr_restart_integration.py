"""PyTorch integration: actual optimizer, training loop, and checkpoint resume."""
import contextlib
import copy
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from mlp_qmmm import b_training
from mlp_qmmm._training import engine
from mlp_qmmm._training.optimization import Scheduler
from test_trainers import sample, cfg_for

class Interrupted(Exception):
    pass

def run(cfg, scores):
    with patch.object(engine, "monitor_value", side_effect=scores), contextlib.redirect_stdout(io.StringIO()):
        return b_training.run(cfg)

def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)

def main():
    torch.set_num_threads(1)
    # Reheating changes the LR, not Adam moments, step counter or model parameters.
    param = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.Adam([param], lr=.001)
    cfg = {"optim": {"lr": .001, "schedule": "exponential_restart",
                      "exponential_restart": {"patience": 1, "restart_lr": .002}}}
    sched = Scheduler(opt, cfg, 1)
    param.square().backward()
    opt.step()
    moments = copy.deepcopy(opt.state[param])
    value = param.detach().clone()
    assert not sched.epoch_step(1.0)
    assert sched.epoch_step(1.0)
    assert sched.lr == sched.start_lr == .002
    for k in moments:
        torch.testing.assert_close(opt.state[param][k], moments[k], rtol=0, atol=0)
    torch.testing.assert_close(param, value, rtol=0, atol=0)

    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        files=[]
        for i in range(12):
            p=root/f"{i:02d}.npz"
            np.savez(p, **sample(i,3,3,False))
            files.append(p)
        cfg=cfg_for("dpmm",files,root/"full",mode="high_demean",schedule="exponential_restart")
        cfg["trainer"].update(epochs=4,export_script=False,early_stop_patience=1)
        cfg["optim"]["exponential_restart"]=dict(factor=.8, patience=2, threshold=.1,
            restart_lr=.002,min_lr=1e-6,max_restarts=1)
        cfg["weight_schedule"]=dict(w_ene=1.,w_grad_max=2.)
        # Epoch 3 is a strict BEST but not a significant improvement since epoch 1.
        # It must save BEST using the original evaluation LR/weight reference.
        scores=[1.,.95,.94,1.]
        run(cfg,scores)
        full=load(root/"full"/"last.pt")
        best=load(root/"full"/"ckpt.pt")
        assert full["epoch"]==4 and best["epoch"]==3
        assert best["lr"]==.002 and best["scheduler_state"]["start_lr"]==.002
        assert best["evaluation_weight_start_lr"]==.001
        assert best["scheduler_state"]["restart"]["restarts"]==1
        records=[json.loads(x) for x in (root/"full"/"epoch_metrics.jsonl").read_text().splitlines()]
        assert records[2]["lr_restarted"] and records[3]["lr"]==.002
        assert records[3]["lr_weight_start"]==.002

        part=copy.deepcopy(cfg)
        part["trainer"]["out_dir"]=str(root/"part")
        original=engine.save_torch
        def save(path,state):
            original(path,state)
            if path.name=="last.pt" and state["epoch"]==3:
                raise Interrupted
        with patch.object(engine,"save_torch",save):
            try: run(part,scores)
            except Interrupted: pass
            else: raise AssertionError("Training should have been interrupted")
        resumed=copy.deepcopy(cfg)
        resumed["trainer"].update(out_dir=str(root/"resumed"),resume_from=str(root/"part"/"last.pt"))
        run(resumed,scores[3:])
        after=load(root/"resumed"/"last.pt")
        assert full["scheduler_state"]==after["scheduler_state"]
        assert full["continuation"]==after["continuation"]
        for k,v in full["model_state"].items():
            torch.testing.assert_close(v,after["model_state"][k],rtol=0,atol=0)
    print("PyTorch LR restart, optimizer retention, BEST evaluation and exact resume PASS")

if __name__=="__main__":
    main()
