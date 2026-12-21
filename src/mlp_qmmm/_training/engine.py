"""Training: engine implementation."""
from __future__ import annotations

from mlp_qmmm._training.batching import BudgetBatchSampler, balanced_plan
from mlp_qmmm.core import multisystem as multi
from mlp_qmmm.core.normalization import fit_reference, reference_for, normalization_signature
import json
from tempfile import TemporaryDirectory
from mlp_qmmm._training.config import prepare_energy, resolve_config, set_seed, split_indices
from mlp_qmmm._training.losses import LossEngine, UncertaintyMTL
from mlp_qmmm._training.optimization import Scheduler, precision_settings, run_epoch
from mlp_qmmm._training.reporting import CSVLog, Progress, duration, export_script
from mlp_qmmm.core.artifacts import export_test_data, export_test_data_streaming, save_torch, write_json, write_yaml
from mlp_qmmm.core.data import FrameDataset, LazyFrameDataset, canonical_frame, configure_species, infer_species
from mlp_qmmm.core.metrics import unit_for
from mlp_qmmm.core.manifest import MANIFEST, write_run_manifest
from mlp_qmmm._training.restart import read_checkpoint, fingerprint, capture_rng, restore_rng, validate_resume, find_best, copy_history
from mlp_qmmm.a_input_types.utils import add_training_targets
from pathlib import Path
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from typing import Callable
import argparse
import importlib
import math
import numpy as np
import platform
import time
import torch
import yaml
from . import transfer


def checkpoint(model, optimizer, scheduler, scaler, mtl, cfg, epoch, monitor, val_unw, energy, split) -> dict:
    return {"epoch": epoch, "model_state": transfer.merged(model),
            "adapter_state":model.state_dict() if cfg["trainer"].get("finetuner") in ("lora","qlora") else None, "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
            "mtl_state": mtl.state_dict() if mtl is not None else None,
            "cfg":cfg, "monitor":monitor, "val_unweighted": val_unw, "lr":scheduler.lr,
            "energy_normalization":energy, "split_indices":split}


def monitor_value(metrics: dict, key: str) -> float:
    return metrics["total_loss_unw"] if key == "val_unw" else metrics["rmse"][key[5:]]


def train(user_cfg: dict, *, flex: bool, collate_fn: Callable) -> dict:
    cfg = resolve_config(user_cfg, flex)
    t = cfg["trainer"]
    if "torch_num_threads" in t:
        torch.set_num_threads(int(t["torch_num_threads"]))
    if "torch_interop_threads" in t:
        torch.set_num_interop_threads(int(t["torch_interop_threads"]))
    seed = int(t["seed"])
    set_seed(seed)
    device = torch.device(t.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type not in ("cpu","cuda"):
        raise ValueError("This trainer currently supports CPU and CUDA only")
    amp, amp_dtype, scaler = precision_settings(t["amp"],device)
    save_path = t.get("save_path")
    out_dir = Path(t.get("out_dir") or (Path(save_path).parent if save_path else "runs"))
    best_path = Path(save_path) if save_path and str(save_path).endswith(".pt") else out_dir/"best.pt"
    if not save_path:
        best_path = out_dir/"ckpt.pt"  # legacy default name
    csv_path = out_dir/"logs"/"train_val_metrics.csv"
    last_path = out_dir/"last.pt"
    t["out_dir"],t["save_path"],t["device"] = str(out_dir),str(best_path),str(device)
    restart_path = Path(t["resume_from"] or t["pretrained_from"]) if (t["resume_from"] or t["pretrained_from"]) else None
    resuming = bool(t["resume_from"])
    old = (read_checkpoint(restart_path) if resuming else transfer.load(restart_path,t)) if restart_path else None
    if t.get("cleanup_only") and out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError("Cleanup requires an empty output directory")
    if restart_path is not None:
        if out_dir.resolve()==restart_path.parent.resolve() or best_path.resolve()==restart_path.resolve():
            raise ValueError("Use a new output directory; source run is read-only")
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError("Restart output directory must be empty")
        if best_path.exists():
            raise FileExistsError("Restart save_path already exists")
    progress_path = Path(t["progress_txt"]) if t.get("progress_txt") else out_dir/"progress.txt" if t["save_progress"] else None
    if restart_path is not None and progress_path is not None and progress_path.exists():
        raise FileExistsError("Restart progress_txt already exists; choose a new path")
    reserved = {out_dir/name for name in ("lineage.json","epoch_metrics.jsonl","run.json","spatial_metrics.jsonl","last.pt","model_state.pt","model_script.pt","model_md.pt","model_md_io.json","test_data.npz","model_io.json","config_used.yml","config_input.yml","energy_normalization.json","training_summary.json","split_indices.json","test_metrics.json","test_metrics_rot.json","dataset_manifest.json","filter_report.json","sampling_summary.json",MANIFEST)} | {csv_path}
    def conflicts(path, candidates):
        return path.resolve() in {x.resolve() for x in candidates} or (path.parent.resolve()==out_dir.resolve() and path.match("model_script_ep*.pt"))
    if conflicts(best_path,reserved):
        raise ValueError("save_path collides with a reserved artifact name")
    if progress_path is not None and conflicts(progress_path,reserved | {best_path}):
        raise ValueError("progress_txt collides with a reserved artifact")
    if not t["overwrite"] and any(x.exists() for x in reserved | {best_path}):
        raise FileExistsError(f"Run outputs already exist in {out_dir}; use new out_dir or trainer.overwrite=true")
    out_dir.mkdir(parents=True,exist_ok=True)
    layout = "packed" if flex else "dense"
    # Mark incomplete before changing any existing artifacts.
    write_run_manifest(out_dir, status="training", artifacts={}, layout=layout)
    if t["overwrite"]:
        for artifact in (best_path,last_path,out_dir/"spatial_metrics.jsonl",out_dir/"model_script.pt",out_dir/"model_md.pt",out_dir/"model_md_io.json",out_dir/"model_state.pt",out_dir/"test_data.npz",out_dir/"test_metrics.json",out_dir/"test_metrics_rot.json",out_dir/"training_summary.json",*out_dir.glob("model_script_ep*.pt")):
            artifact.unlink(missing_ok=True)
    wall = time.time()
    cache_parent=cfg.get("storage",{}).get("cache_dir")
    if cache_parent: Path(cache_parent).mkdir(parents=True,exist_ok=True)
    with Progress(progress_path,t) as log, TemporaryDirectory(prefix="mlp-qmmm-data-",dir=cache_parent) as cache:
        log.log(f"Loading frames with adapter={cfg['adapter']} ...")
        from mlp_qmmm.a_parser import get_adapter
        # Historical lazy import may require the module filename before the 'numpy' alias exists.
        adapter_name = "numpy_folder" if cfg["adapter"] == "numpy" else cfg["adapter"]
        reader = get_adapter(adapter_name)
        modern=multi.enabled(cfg)
        if modern:
            frames,data_hash=multi.load_frames(cfg,flex,cache,log.log)
            meta=frames.metadata
            split,filter_report=multi.filter_split(meta,multi.make_split(meta,cfg),cfg)
            write_json(out_dir/"dataset_manifest.json",multi.manifest(meta,split))
            write_json(out_dir/"filter_report.json",filter_report)
            log.log(f"Multisystem preprocessing: {len(filter_report['excluded'])} excluded frames; thresholds fit on training only")
        else:
            options=dict(cfg["adapter_kwargs"])
            if adapter_name=="numpy_folder":
                for ext in ("json","txt"):
                    key=f"summary_{ext}_path"
                    if not options.get(key):
                        options[key]=str(out_dir/f"parse_summary.{ext}")
            frames = [canonical_frame(f,flex) for f in reader(cfg["input"],**options)]
            if not frames: raise ValueError("Adapter returned no frames")
            data_hash = fingerprint(frames)
            meta=frames
            split=({"train":list(range(len(frames))),"val":[],"test":[]} if t.get("cleanup_only")
                   else split_indices(len(frames),float(t["val_fraction"]),float(t["test_fraction"]),seed))
        log.log(f"Loaded {len(meta)} frames. Split counts { {k:len(v) for k,v in split.items()} }")
        if t.get("cleanup_only"):
            from .cleanup import export
            export(frames,meta,split,cfg,out_dir,data_hash,log.log)
            write_yaml(out_dir/"config_input.yml",user_cfg)
            write_run_manifest(out_dir,status="cleaned",artifacts={"clean":out_dir/"clean"/"manifest.json"},layout=layout)
            return
        if old is not None:
            if not resuming and (t.get("preserve_split") or data_hash==old.get("data_sha256")):
                if data_hash!=old.get("data_sha256"):
                    raise ValueError("Parsed dataset changed. Use a new-data fine-tune.")
                if any(t[k]!=old["cfg"]["trainer"][k] for k in ("seed","val_fraction","test_fraction")) or split!=old["split_indices"]:
                    raise ValueError("Same-data restart requires original seed, fractions and exact split indices")
                split=old["split_indices"]
            old_species = old["cfg"]["trainer"]["species"]
            if t.get("species") is None:
                t["species"] = old_species
            if t["species"] != old_species:
                raise ValueError("Checkpoint species vocabulary/order must be preserved")
        species = infer_species(meta,t.get("species"))
        configure_species(cfg,species)
        if old is not None:
            if cfg["model"] != old["cfg"]["model"]:
                raise ValueError("Restart requires identical resolved model configuration")
            if resuming:
                validate_resume(cfg,old,flex)
                if split != old["split_indices"]:
                    raise ValueError("Checkpoint dataset split differs")
                old_hash = old.get("data_sha256")
                if old_hash and old_hash != data_hash:
                    raise ValueError("Parsed dataset changed since checkpoint")
                if not old_hash:
                    log.log("WARNING: legacy checkpoint has no dataset fingerprint; verify original file order and contents.")
                    old_split_file=restart_path.parent/"split_indices.json"
                    if old_split_file.is_file():
                        sources=json.loads(old_split_file.read_text()).get("sources")
                        current=[str(np.asarray(f.get("__file__",[""])).reshape(-1)[0]) for f in meta]
                        if sources is not None and sources!=current:
                            raise ValueError("Legacy checkpoint source file ordering changed")
        train_species = {int(z) for i in split["train"] for z in meta[i]["qm_Z"]}
        unseen = set(species).intersection({int(z) for f in meta for z in f["qm_Z"]}) - train_species
        if unseen:
            log.log(f"WARNING: species {sorted(unseen)} occur only outside training; their parameters are not supervised.")
        energy = fit_reference(meta,split["train"],cfg["adapter_kwargs"]["energy_mode"],cfg["energy_normalization"]) if modern else prepare_energy(frames,split,cfg)
        if old is not None and (resuming or not t.get("refit_reference")):
            saved_energy=old["energy_normalization"]
            if modern != ("method" in saved_energy):
                raise ValueError("Restart requires the same legacy or multisystem normalization pathway")
            if modern and (saved_energy["method"]!=energy["method"] or cfg["energy_normalization"].get("scale")!=old["cfg"]["energy_normalization"].get("scale")):
                raise ValueError("Restart preserves the original energy reference method and scale policy; start fresh to change them")
            if saved_energy["mode"] != energy["mode"]:
                raise ValueError("Restart requires the same energy_mode to preserve output semantics")
            if resuming and saved_energy.get("fit_source") != "checkpoint" and energy != saved_energy:
                raise ValueError("Recomputed energy normalization differs from checkpoint")
            # Preserve the physical interpretation of the pretrained output.
            energy=dict(saved_energy)
            if not resuming:
                energy["fit_source"]="checkpoint"
            if not modern:
                add_training_targets(frames,energy_mode=energy["mode"],stats=energy["stats"],compute_deltas=bool(cfg["adapter_kwargs"].get("compute_deltas",True)))
            log.log("Using checkpoint energy normalization (reference and scale).")
        if modern:
            for i in (j for ids in split.values() for j in ids): reference_for(meta[i],energy)
            frames.norm=energy
            if energy.get("rank_deficient"): log.log(f"WARNING: atomic reference rank {energy['rank']} of {len(energy['species'])}; only compositions in the fitted row space are supported.")
            states={(str(f.get('formal_charge','')),str(f.get('multiplicity',''))) for f in meta}
            if len(states)>1: log.log("WARNING: QM charge/spin metadata are not neural-network inputs; distinct electronic states may not be distinguishable.")
            dataset=LazyFrameDataset(frames,species,cfg,flex)
        else:
            if flex and len({tuple(sorted(np.asarray(f["qm_Z"]).tolist())) for f in frames})>1:
                log.log("WARNING: heterogeneous QM compositions; no composition-dependent energy baseline is fitted. Consider disabling global adapter energy-outlier filtering.")
            log.log("Note: adapter outlier filtering precedes splitting; " + ("checkpoint normalization is retained." if old is not None else "only energy normalization is refit here."))
            dataset = FrameDataset(frames,species,cfg,flex)
        m = cfg["model"]
        model_cls = getattr(importlib.import_module(m["module"]),m["class"])
        if (m.get("md_stability") or {}).get("enabled",False) and m["md_stability"].get("repulsion",True) and float(energy["scale_eV"]) != 1.0:
            raise ValueError("Physical repulsion requires scale_eV=1; use demeaned or raw energy")
        if "init_seed" in t:
            set_seed(t["init_seed"])
        model = model_cls(cfg).to(device)
        source=t.get("resume_from") or t.get("pretrained_from")
        lineage=dict(data_sha256=data_hash,parent=str(Path(source).resolve()) if source else None,
                     parent_sha256=transfer.digest(Path(source)) if source else None,
                     architecture=m["architecture"] if "architecture" in m else m["class"],
                     split_seed=seed,init_seed=t.get("init_seed",seed),
                     qm_Z=None if flex else np.asarray(meta[0]["qm_Z"]).tolist(),
                     operation="resume" if resuming else t.get("finetuner","full") if source else "fresh")
        write_json(out_dir/"lineage.json",lineage)
        if old is not None and not resuming:
            if t.get("source_format")=="script":
                keys=set(model.state_dict())
                buffers=dict(model.named_buffers())
                for key in set(old["model_state"])-keys:
                    if key not in buffers or not torch.allclose(buffers[key].cpu(),old["model_state"][key]):
                        raise ValueError(f"Script buffer mismatch: {key}")
                    del old["model_state"][key]
            model.load_state_dict(old["model_state"],strict=True)
        dense_count=sum(p.numel() for p in model.parameters())
        transfer.apply(model,t)
        if resuming:
            model.load_state_dict(old.get("adapter_state") or old["model_state"],strict=True)
        # Preserve the supplied architecture configuration and explicit type capacity.
        param_counts = {"parameters_total":sum(p.numel() for p in model.parameters()),"dense_export_parameters":dense_count,
                        "parameters_trainable":sum(p.numel() for p in model.parameters() if p.requires_grad),
                        "buffers":sum(b.numel() for b in model.buffers())}
        log.log(f"Training method {t.get('finetuner','full')} | trainable {param_counts['parameters_trainable']:,} | dense export {dense_count:,}")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        bs,nw = int(t["batch_size"]),int(t["num_workers"])
        loaders = {}
        for name,indices in split.items():
            if not indices:
                continue
            subset = Subset(dataset,indices)
            loader_seed = seed+{"train":1,"val":2,"test":3}[name]
            opts = dict(num_workers=nw,pin_memory=bool(t["pin_memory"]) and device.type=="cuda",
                        persistent_workers=bool(t["persistent_workers"]) and nw>0,
                        collate_fn=collate_fn,generator=torch.Generator().manual_seed(loader_seed))
            order=buckets=slot_costs=None
            if modern and name=="train":
                order,buckets,slot_costs,quota=balanced_plan(meta,indices,cfg,loader_seed)
                write_json(out_dir/"sampling_summary.json",{"train_epoch_system_counts":quota,"strategy":cfg["sampling"].get("strategy","uniform_frames"),"budget_policy":"system_maximum_cost" if slot_costs is not None else "actual_frame_cost"})
            if order is not None or (flex and any(t[k] is not None for k in BudgetBatchSampler.KEYS)):
                sampler = BudgetBatchSampler(subset,t,shuffle=name=="train",seed=loader_seed,order=order,buckets=buckets,slot_costs=slot_costs)
                loaders[name] = DataLoader(subset,batch_sampler=sampler,**opts)
            else:
                loaders[name] = DataLoader(subset,batch_size=bs,shuffle=name=="train",**opts)
        keys = list(cfg["losses"])
        mtl = UncertaintyMTL(keys).to(device) if cfg["weighting"]["uncertainty"] else None
        params = [p for p in model.parameters() if p.requires_grad]+(list(mtl.parameters()) if mtl is not None else [])
        opt_cls = torch.optim.AdamW if cfg["optim"].get("algorithm")=="adamw" else torch.optim.Adam
        optimizer = opt_cls(params,lr=float(cfg["optim"]["lr"]),weight_decay=float(cfg["optim"]["weight_decay"]))
        sched = Scheduler(optimizer,cfg,len(loaders["train"]))
        if old is not None:
            if resuming:
                optimizer.load_state_dict(old["optimizer_state"])
                sched.load_state_dict(old["scheduler_state"])
                scaler.load_state_dict(old["scaler_state"])
                if mtl is not None:
                    mtl.load_state_dict(old["mtl_state"],strict=True)
        engine = LossEngine(cfg,energy,mtl,sched.start_lr)
        if t.get("curvature_weight",0) or t.get("repulsion_weight",0):
            from .scans import ReferenceScans
            engine.scans = ReferenceScans(t["scan_file"],species,float(t.get("curvature_weight",0)),
                                          float(t.get("repulsion_weight",0)))
            log.log("Auxiliary reference scans enabled for training only. Validation uses held-out frame labels.")
        csv_log = CSVLog(csv_path,keys,mtl is not None)
        info=dict(format="mlp-qmmm-transfer-1",config=user_cfg,resolved=cfg,
                  data_sha256=data_hash,split_indices=split,energy_normalization=energy,
                  best_path=str(best_path),last_path=str(last_path),scripts={})
        write_json(out_dir/"run.json",info)
        write_yaml(out_dir/"config_used.yml",cfg)
        write_yaml(out_dir/"config_input.yml",user_cfg)
        write_json(out_dir/"energy_normalization.json",energy)
        write_json(out_dir/"split_indices.json",{**split,"index_basis":"canonical frame order before statistical filtering" if modern else "adapter-kept frame order","sources":[str(np.asarray(f.get("__file__",[""])).reshape(-1)[0]) for f in meta]})
        write_json(out_dir/"model_io.json",{"input_keys":m["inputs"],"loss_keys":keys,"masks":cfg["masks"],"species":species,"species_to_type":{str(z):i for i,z in enumerate(species)},"amp":amp,"device":str(device),"layout":"packed" if flex else "dense","energy_normalization":energy,"rmse_units":"physical eV-based; loss energy may be normalized"})
        if t["save_test_data"] and split["test"]:
            if modern and frames.backend!="memory":
                export_test_data_streaming(out_dir/"test_data.npz",frames,split["test"],flex)
            else:
                export_test_data(out_dir/"test_data.npz",[frames[i] for i in split["test"]],flex)
        log.header(flex=flex,device=device,species=species,params=param_counts["parameters_trainable"],split=split,energy=energy,model=m["class"])
        common = dict(input_keys=m["inputs"],center=bool(t["center"]),amp=amp,amp_dtype=amp_dtype,scaler=scaler,scheduler=sched,grad_clip=float(t["grad_clip"]))
        epochs,patience = int(t["epochs"]),int(t["early_stop_patience"])
        best,best_epoch,patience_best,bad = float("inf"),0,float("inf"),0
        epoch_seconds=[]
        goal_count=0
        reason="max_epochs"
        best_val_unw=float("inf")
        start_epoch=1
        if resuming:
            start_epoch=int(old["epoch"])+1
            previous_best=find_best(restart_path,old)
            best,best_epoch,best_val_unw=float(previous_best["monitor"]),int(previous_best["epoch"]),float(previous_best["val_unweighted"])
            previous_best=dict(previous_best)
            previous_best["cfg"]=cfg
            save_torch(best_path,previous_best)
            cont=old.get("continuation")
            if cont:
                if old["cfg"]["trainer"].get("device") != str(device):
                    log.log("WARNING: training device changed; exact numerical continuation is not guaranteed.")
                patience_best,bad,goal_count=cont["patience_best"],cont["bad"],cont["goal_count"]
                restore_rng(old["rng_state"],loaders,device)
                if t["persistent_workers"] and nw:
                    log.log("WARNING: persistent worker processes are recreated; exact RNG trajectory is not guaranteed.")
            else:
                patience_best=best
                log.log("WARNING: legacy checkpoint lacks RNG and stopping counters; these are reinitialized.")
            del previous_best
            if not copy_history(restart_path,csv_path,start_epoch-1):
                log.log("WARNING: source metrics CSV not found; new log begins at resumed epoch.")
            log.log(f"Resuming epoch {start_epoch}; prior best epoch {best_epoch}; LR={sched.lr:.6g}")
        elif old is not None:
            log.log(f"Loaded pretrained model from epoch {old.get('epoch','unknown')}; optimizer and scheduler reset.")
        del old
        for ep in range(start_epoch,epochs+1):
            start=time.monotonic()
            starting_lr=optimizer.param_groups[0]["lr"]
            tr = run_epoch(loaders["train"],model,engine,device,rotate=bool(t["rot_aug"]),optimizer=optimizer,progress=log.batch(ep,epochs,"train",start),**common)
            va = run_epoch(loaders["val"],model,engine,device,rotate=False,progress=log.batch(ep,epochs,"validate",start),**common)
            if engine.spatial:
                with (out_dir/"spatial_metrics.jsonl").open("w" if ep==start_epoch else "a") as report:
                    report.write(json.dumps({"epoch":ep,"validation":va.get("spatial",{}),
                                             "preclip":tr.get("preclip"),"train_gradient_norms":tr["gradient_norms"]},allow_nan=False)+"\n")
            vr = run_epoch(loaders["val"],model,engine,device,rotate=True,**common) if t["val_rot_eval"] else None
            log.clear()
            score=monitor_value(va,t["monitor"])
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation monitor")
            record=dict(epoch=ep,lr=starting_lr,monitor=score,seconds=time.monotonic()-start,
                        units="eV-based",train_rmse=tr["rmse"],validation_rmse=va["rmse"],
                        clipping_fraction=tr["clip_hits"]/max(1,tr["batches"]),
                        preclip=tr.get("preclip"),tasks=tr["gradient_norms"],skipped=tr["skipped_steps"])
            for field in ("train_rmse","validation_rmse"):
                record[field]={k:v if math.isfinite(v) else None for k,v in record[field].items()}
            # Save the absolute best; min_delta governs patience only.
            improved=score<best
            if improved:
                best,best_epoch,best_val_unw=score,ep,va["total_loss_unw"]
            if score < patience_best-float(t["early_stop_min_delta"]):
                patience_best,bad=score,0
            else:
                bad+=1
            sigmas=mtl.sigmas() if mtl is not None else {}
            lr_eval=sched.lr
            weight_start_lr_eval=engine.start_lr
            changed=sched.epoch_step(score)
            if sched.restart is not None:
                if changed:
                    engine.start_lr=sched.start_lr
                    bad=0  # Give the new LR cycle a fresh early-stop window.
                    log.log(f"  LR RESTART {sched.restart.restarts}/{sched.restart.options['max_restarts']}: "
                            f"{lr_eval:.3e} -> {sched.lr:.3e} (next epoch; model and optimizer retained)")
                record.update(lr_next=sched.lr, lr_restarted=changed,
                              lr_restart_count=sched.restart.restarts,
                              lr_restart_wait=sched.restart.bad,
                              lr_weight_start=weight_start_lr_eval)
            elif changed:
                log.log(f"  Mixed scheduler plateau reduction: LR -> {sched.lr:.3e}")
            with (out_dir/"epoch_metrics.jsonl").open("w" if ep==start_epoch else "a") as stream:
                print(json.dumps(record,allow_nan=False),file=stream)
            if t["save_script_every"] and ep%int(t["save_script_every"])==0:
                with torch.random.fork_rng(devices=[]):
                    snapshot=model_cls(cfg).to(device)
                snapshot.load_state_dict(transfer.merged(model))
                export_script(snapshot,out_dir/f"model_script_ep{ep:04d}.pt",log)
                del snapshot
            seconds=time.monotonic()-start
            epoch_seconds.append(seconds)
            csv_log.append(ep,"train",tr,sigmas,sched.lr,seconds)
            csv_log.append(ep,"val",va,sigmas,sched.lr,seconds)
            if vr is not None:
                csv_log.append(ep,"val_rot",vr,sigmas,sched.lr,seconds)
            goal=t["goal_stop"]
            if goal["enabled"] and ep%int(goal["check_every"])==0:
                met=all(va["rmse"][k]*unit_for(k,goal["units"])[0]<=float(v) for k,v in goal["thresholds"].items())
                goal_count=goal_count+1 if met else 0
            if improved or t["save_last"]:
                state=checkpoint(model,optimizer,sched,scaler,mtl,cfg,ep,score,va["total_loss_unw"],energy,split)
                state["evaluation_lr"]=lr_eval
                state["evaluation_weight_start_lr"]=weight_start_lr_eval
                state["data_sha256"]=data_hash
                state["continuation"]={"best_epoch":best_epoch,"patience_best":patience_best,"bad":bad,"goal_count":goal_count}
                state["rng_state"]=capture_rng(loaders,device)
                if improved:
                    save_torch(best_path,state)
                if t["save_last"]:
                    save_torch(last_path,state)
                del state
            stop_goal=bool(goal["enabled"] and goal_count>=int(goal["patience"]))
            stop_pat=bool(patience and bad>=patience and not (sched.restart is not None and sched.restart.can_restart))
            if ep%int(t["print_every"])==0 or ep==1 or ep==epochs or stop_goal or stop_pat or (sched.restart is not None and changed):
                log.epoch(ep,epochs,tr,va,elapsed=seconds,eta=np.mean(epoch_seconds)*(epochs-ep),best=best,improved=improved,bad=bad,lr_next=sched.lr,sigmas=sigmas)
            if stop_goal or stop_pat:
                reason="goal_stop" if stop_goal else "early_stop"
                break
        # Test exactly the best model and its uncertainty weights and LR-dependent objective.
        state=torch.load(best_path,map_location=device,weights_only=True)
        if state.get("adapter_state"):
            model=model_cls(cfg).to(device)
        model.load_state_dict(state["model_state"],strict=True)
        if mtl is not None:
            mtl.load_state_dict(state["mtl_state"],strict=True)
        engine.start_lr=float(state.get("evaluation_weight_start_lr",state["scheduler_state"]["start_lr"]))
        for g in optimizer.param_groups:
            g["lr"]=state["evaluation_lr"]
        log.log(f"Restored best checkpoint: epoch {best_epoch} | {t['monitor']}={best:.6g}")
        test=None
        def test_payload(metrics):
            return {"spatial":metrics.get("spatial",{}),"loss_weighted":metrics["total_loss"],"loss_unweighted":metrics["total_loss_unw"],"per_key":metrics["loss"],"per_key_rmse":metrics["rmse"],"counts":metrics["counts"],"rmse_units":"physical eV-based"}
        if "test" in loaders:
            test=run_epoch(loaders["test"],model,engine,device,rotate=False,require_observations=False,**common)
            write_json(out_dir/"test_metrics.json",test_payload(test))
            if t["test_rot_eval"]:
                test_rot=run_epoch(loaders["test"],model,engine,device,rotate=True,require_observations=False,**common)
                write_json(out_dir/"test_metrics_rot.json",test_payload(test_rot))
            log.log("Final test RMSE (best checkpoint)")
            for k,v in test["rmse"].items():
                mul,unit=unit_for(k,t["print_units"])
                log.log(f"  {k:<20} {v*mul:12.5g} {unit}")
        save_torch(out_dir/"model_state.pt",model.state_dict())
        script_ok=export_script(model,out_dir/"model_script.pt",log) if t["export_script"] else False
        md_script_ok=False
        if script_ok and not flex and m["class"]=="EIEGNNEquivariant":
            from mlp_qmmm.b_nn_types.md_export import PhysicalMDExport
            md_script_ok=export_script(PhysicalMDExport(model,energy["scale_eV"]),out_dir/"model_md.pt",log)
            if md_script_ok:
                write_json(out_dir/"model_md_io.json", {"md_stability":m.get("md_stability",{}),"model":"model_md.pt","layout":"dense","input_keys":m["inputs"],"species_z_ordered":species,"energy_unit":"eV","gradient_unit":"eV/angstrom","mm_esp_unit":"eV/e","mm_espgrad_unit":"eV/(e*angstrom)","gradient_type":"gradient","source_scale_eV":energy["scale_eV"],"reference":"coordinate-independent training references omitted","surface":energy["mode"]})

        info["scripts"]={p.name:transfer.digest(p) for p,ok in [(out_dir/"model_script.pt",script_ok),(out_dir/"model_md.pt",md_script_ok)] if ok}
        info["best_epoch"]=best_epoch
        write_json(out_dir/"run.json",info)
        summary={"host":{"python":platform.python_version(),"torch":str(torch.__version__),"cuda_available":torch.cuda.is_available(),"cuda_device_count":torch.cuda.device_count(),"device":str(device)},
            "run":{"out_dir":str(out_dir),"start_time_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime(wall)),"wall_seconds_total":time.time()-wall,"epochs_ran":len(epoch_seconds),"start_epoch":start_epoch,"last_epoch":ep,"restart_source":str(restart_path) if restart_path else None,"restart_mode":"resume" if resuming else "pretrained" if restart_path else None,"per_epoch_seconds":epoch_seconds,"batch_size":bs,"num_workers":nw,"amp_mode":amp,"layout":"packed" if flex else "dense","stop_reason":reason,"dataset_sizes":{**{k:len(v) for k,v in split.items()},"total":sum(map(len,split.values())),"canonical_frames":len(frames)},"peak_cuda_bytes":int(torch.cuda.max_memory_allocated(device)) if device.type=="cuda" else None},
            "model":{"class":m["module"]+"::"+m["class"],"param_counts":param_counts,"species":species,"script_exported":script_ok,"md_script_exported":md_script_ok},
            "optimizer":{"type":"Adam","lr_start":sched.start_lr,"weight_decay":float(cfg["optim"]["weight_decay"]),"scheduler":{"type":sched.kind}},
            "best":{"epoch":best_epoch,"monitor":t["monitor"],"monitor_value":best,"val_unweighted":best_val_unw,"test_weighted":test["total_loss"] if test else None,"test_unweighted":test["total_loss_unw"] if test else None},"energy_normalization":energy}
        summary["artifacts_bytes"]={str(p.relative_to(out_dir)):p.stat().st_size for p in (out_dir/"config_used.yml",out_dir/"config_input.yml",out_dir/"model_io.json",out_dir/"energy_normalization.json",out_dir/"split_indices.json",out_dir/"model_state.pt",out_dir/"model_script.pt",out_dir/"model_md.pt",out_dir/"model_md_io.json",out_dir/"test_data.npz",out_dir/"test_metrics.json",out_dir/"test_metrics_rot.json",csv_path,last_path) if p.is_file()}
        summary["artifacts_bytes"]["best_checkpoint"] = best_path.stat().st_size
        write_json(out_dir/"training_summary.json",summary)
        write_run_manifest(out_dir, status="complete", layout=layout, best_epoch=best_epoch,
            artifacts={"config":out_dir/"config_used.yml", "model_io":out_dir/"model_io.json",
                       "normalization":out_dir/"energy_normalization.json", "best_checkpoint":best_path,
                       "last_checkpoint":last_path if t["save_last"] else None,
                       "state_dict":out_dir/"model_state.pt", "torchscript":out_dir/"model_script.pt" if script_ok else None,
                       "md_torchscript":out_dir/"model_md.pt" if md_script_ok else None, "md_io":out_dir/"model_md_io.json" if md_script_ok else None,
                       "test_data":out_dir/"test_data.npz" if t["save_test_data"] and split["test"] else None,
                       "training_metrics":csv_path, "training_summary":out_dir/"training_summary.json",
                       "dataset_manifest":out_dir/"dataset_manifest.json" if modern else None,"filter_report":out_dir/"filter_report.json" if modern else None,"sampling_summary":out_dir/"sampling_summary.json" if modern else None})
        log.log(f"Finished | {reason} | {duration(time.time()-wall)} | artifacts: {out_dir}")
        return summary


def cli(run: Callable, *, flex: bool):
    p=argparse.ArgumentParser(description=f"MLP-QMMM {'flexible' if flex else 'static'} trainer")
    p.add_argument("config",type=Path,help="YAML configuration")
    p.add_argument("--check-config",action="store_true",help="Validate and print resolved config without loading data or model")
    p.add_argument("--strict-schema",action="store_true",help="Also validate JSON Schema")
    args=p.parse_args()
    try:
        cfg=yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if args.strict_schema:
            from mlp_qmmm.core.schema import validate_config
            validate_config("trainer", cfg)
        if args.check_config:
            print(yaml.safe_dump(resolve_config(cfg,flex),sort_keys=False)); return
    except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as exc:
        p.error(str(exc))
    run(cfg)
