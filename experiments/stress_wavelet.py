"""Stress test: the real antenna is not the one the physics model assumes.

Site B data are simulated with a 0.85 GHz wavelet, while the physics loss
still assumes 1.0 GHz. This tests how much of the gain survives a
realistic model error. Requires checkpoints from run_experiments.py.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gprps.forward import GPRConfig
from gprps.data import make_dataset
from gprps.model import LayerNet, from_unit
from gprps.train import adapt
from gprps.classical import interpret

torch.set_num_threads(os.cpu_count())
torch.manual_seed(0)
RES = os.path.join(os.path.dirname(__file__), "..", "results")

cfg_true = GPRConfig(f0=0.85)   # what the ground actually returns
cfg_model = GPRConfig(f0=1.0)   # what the physics loss assumes

XA, PA = make_dataset("A", 2000, cfg_model, seed=1)
XB_pool, _ = make_dataset("B", 400, cfg_true, seed=5)
XB_test, PB_test = make_dataset("B", 300, cfg_true, seed=4)


@torch.no_grad()
def predict(m, X, bs=50):
    return {k: v.numpy() for k, v in from_unit(torch.cat([m(X[i:i + bs]) for i in range(0, len(X), bs)])).items()}


def mae(pred):
    return {k + "_mae_mm": float(np.mean(np.abs(pred[k] - PB_test[k].numpy())) * 1000) for k in ["h1", "h2"]}


sup = LayerNet(); sup.load_state_dict(torch.load(os.path.join(RES, "supervised_A.pt"))); sup.eval()
out = {"Supervised (Site A only)": mae(predict(sup, XB_test))}

cl = [interpret(XB_test[i, 0].numpy(), cfg_model) for i in range(len(XB_test))]
out["Conventional picking"] = mae({k: np.stack([c[k] for c in cl]) for k in ["h1", "h2"]})

phys = LayerNet(); phys.load_state_dict(sup.state_dict()); phys.train()
adapt(phys, XA, PA, XB_pool, 600, cfg_model, cores=None, use_physics=True, tag="phys-mismatch")
phys.eval()
out["Physics-supervised (wrong wavelet assumed)"] = mae(predict(phys, XB_test))

for k, v in out.items():
    print(f"{k:45s} " + "  ".join(f"{a}={b:.1f}" for a, b in v.items()))
json.dump(out, open(os.path.join(RES, "stress_wavelet.json"), "w"), indent=2)
