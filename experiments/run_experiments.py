"""Run every experiment, save checkpoints and write results/metrics.json.

Usage:  python experiments/run_experiments.py [--quick]
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gprps.forward import GPRConfig
from gprps.data import make_dataset
from gprps.model import LayerNet, from_unit
from gprps.train import train_supervised, adapt
from gprps.classical import interpret, calibrate_e2

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline")
args = ap.parse_args()

torch.set_num_threads(os.cpu_count())
torch.manual_seed(0)
ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
logf = open(os.path.join(RES, "train_log.txt"), "a")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n"); logf.flush()


Q = args.quick
N_TRAIN_A = 200 if Q else 2000
N_POOL_B = 64 if Q else 400      # unlabelled Site B scans used for adaptation
N_TEST = 32 if Q else 300
SUP_STEPS = 30 if Q else 1500
ADAPT_STEPS = 20 if Q else 600
N_CORE_SCANS, CORES_PER_SCAN = 10, 2   # 20 labelled traces from Site B in total

cfg = GPRConfig()
log(f"=== run {time.strftime('%Y-%m-%d %H:%M')} quick={Q}")
XA, PA = make_dataset("A", N_TRAIN_A, cfg, seed=1)
XA_test, PA_test = make_dataset("A", N_TEST, cfg, seed=3)
XB_test, PB_test = make_dataset("B", N_TEST, cfg, seed=4)
XB_pool, PB_pool = make_dataset("B", N_POOL_B, cfg, seed=5)   # labels never used except at cores
XB_lab, PB_lab = make_dataset("B", N_TRAIN_A, cfg, seed=6)    # only for the oracle upper bound

# A handful of cores: 2 labelled traces in each of 10 Site B scans
g = torch.Generator().manual_seed(7)
core_idx = torch.arange(N_CORE_SCANS)
mask = torch.zeros(N_CORE_SCANS, XB_pool.shape[-1])
for i in range(N_CORE_SCANS):
    mask[i, torch.randperm(mask.shape[1], generator=g)[:CORES_PER_SCAN]] = 1
cores = (XB_pool[core_idx], {k: v[core_idx] for k, v in PB_pool.items()}, mask)


def ckpt(name):
    return os.path.join(RES, f"{name}{'_quick' if Q else ''}.pt")


def get_model(name, build):
    path = ckpt(name)
    m = LayerNet()
    if os.path.exists(path):
        m.load_state_dict(torch.load(path)); log(f"loaded {name}")
    else:
        build(m); torch.save(m.state_dict(), path)
    return m.eval()


@torch.no_grad()
def predict(m, X, bs=50):
    outs = [m(X[i:i + bs]) for i in range(0, X.shape[0], bs)]
    return {k: v.numpy() for k, v in from_unit(torch.cat(outs)).items()}


def metrics(pred, truth):
    out = {}
    for k in ["h1", "h2"]:
        out[f"{k}_mae_mm"] = float(np.mean(np.abs(pred[k] - truth[k].numpy())) * 1000)
    for k in ["e1", "e2", "e3"]:
        if k in pred:
            out[f"{k}_mape_pct"] = float(np.mean(np.abs(pred[k] - truth[k].numpy()) / truth[k].numpy()) * 100)
    return out


# ---- models ---------------------------------------------------------------
sup = get_model("supervised_A", lambda m: train_supervised(m, XA, PA, SUP_STEPS, log=log, tag="supA"))
oracle = get_model("oracle_B", lambda m: train_supervised(m, XB_lab, PB_lab, SUP_STEPS, log=log, tag="oracleB"))


def from_sup(m):
    m.load_state_dict(sup.state_dict()); m.train()
    return m


cores_only = get_model("cores_only", lambda m: adapt(from_sup(m), XA, PA, XB_pool, ADAPT_STEPS, cfg,
                                                     cores=cores, use_physics=False, log=log, tag="cores"))
phys = get_model("physics", lambda m: adapt(from_sup(m), XA, PA, XB_pool, ADAPT_STEPS, cfg,
                                            cores=None, use_physics=True, log=log, tag="phys"))
phys_cores = get_model("physics_cores", lambda m: adapt(from_sup(m), XA, PA, XB_pool, ADAPT_STEPS, cfg,
                                                        cores=cores, use_physics=True, log=log, tag="phys+cores"))

# ---- evaluation -----------------------------------------------------------
methods = {
    "Supervised (Site A only)": sup,
    "Supervised + 20 cores": cores_only,
    "Physics-supervised": phys,
    "Physics-supervised + 20 cores": phys_cores,
    "Oracle (2000 labelled Site B scans)": oracle,
}
results = {"A": {}, "B": {}}
preds_B = {}
for site, X, P in [("A", XA_test, PA_test), ("B", XB_test, PB_test)]:
    cl = [interpret(X[i, 0].numpy(), cfg) for i in range(X.shape[0])]
    cl = {k: np.stack([c[k] for c in cl]) for k in ["h1", "h2", "e1"]}
    results[site]["Conventional picking"] = metrics(cl, P)
    if site == "B":
        preds_B["Conventional picking"] = cl
        e2_cal = calibrate_e2(cores[0][:, 0].numpy(), cores[1]["h2"].numpy(), cores[2].numpy(), cfg)
        log(f"core-calibrated base permittivity: {e2_cal:.2f}")
        cc = [interpret(X[i, 0].numpy(), cfg, e2_nominal=e2_cal) for i in range(X.shape[0])]
        cc = {k: np.stack([c[k] for c in cc]) for k in ["h1", "h2", "e1"]}
        results[site]["Conventional picking + 20 cores"] = metrics(cc, P)
        preds_B["Conventional picking + 20 cores"] = cc
    for name, m in methods.items():
        pr = predict(m, X)
        results[site][name] = metrics(pr, P)
        if site == "B":
            preds_B[name] = pr

for site in results:
    log(f"\n--- Site {site} test ({N_TEST} B-scans x 64 traces)")
    for name, r in results[site].items():
        log(f"{name:40s} " + "  ".join(f"{k}={v:.1f}" for k, v in r.items()))

json.dump({"config": dict(n_train_A=N_TRAIN_A, n_pool_B=N_POOL_B, n_test=N_TEST,
                          sup_steps=SUP_STEPS, adapt_steps=ADAPT_STEPS,
                          n_core_traces=N_CORE_SCANS * CORES_PER_SCAN, quick=Q),
           "results": results},
          open(os.path.join(RES, f"metrics{'_quick' if Q else ''}.json"), "w"), indent=2)
np.savez_compressed(os.path.join(RES, f"preds_B{'_quick' if Q else ''}.npz"),
                    scan=XB_test[:8, 0].numpy(),
                    **{f"true_{k}": v[:8].numpy() for k, v in PB_test.items()},
                    **{f"{n}|{k}": v[:8] for n, d in preds_B.items() for k, v in d.items()})
log("done")
