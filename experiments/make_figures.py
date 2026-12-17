"""Build the README figures from results/metrics.json and results/preds_B.npz."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gprps.forward import GPRConfig, interface_times_and_amplitudes
from gprps.data import make_dataset, DX

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, BASE_GRAY = "#257de0", "#f47230", "#00b894", "#b0b0b0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
DIVERGING = LinearSegmentedColormap.from_list("bwr_sys", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b82a2b"])

cfg = GPRConfig()
M = json.load(open(os.path.join(RES, "metrics.json")))["results"]

# ---- Figure 1: the two sites ----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, site, title in [(axes[0], "A", "Site A: dry, standard materials (labelled)"),
                        (axes[1], "B", "Site B: wetter, different materials (unlabelled)")]:
    X, P = make_dataset(site, 1, cfg, seed=11)
    T, _ = interface_times_and_amplitudes(P["h1"], P["h2"], P["e1"], P["e2"], P["e3"], cfg)
    x = np.arange(X.shape[-1]) * DX
    ax.imshow(X[0, 0].numpy(), aspect="auto", cmap=DIVERGING, vmin=-0.12, vmax=0.12,
              extent=[x[0], x[-1], cfg.t_max, 0])
    for k, lab in [(1, "asphalt / base"), (2, "base / subgrade")]:
        ax.plot(x, T[0, :, k].numpy(), ls=(0, (4, 3)), lw=1.2, color=INK)
        ax.text(x[1], T[0, 1, k].item() - 0.35, lab, va="bottom", fontsize=8, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.set_xlabel("Distance along survey line (m)")
    ax.set_ylim(17, 1)
axes[0].set_ylabel("Two-way travel time (ns)")
fig.suptitle("Same physics, different ground: the interfaces in Site B arrive later and with different strengths",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.text(0.01, -0.03, "Dashed lines = true interface times. Colour = GPR amplitude (blue negative, red positive).",
         fontsize=8, color=INK2)
fig.savefig(os.path.join(FIG, "fig1_sites.png"))
plt.close(fig)

# ---- Figure 2: Site B errors ----------------------------------------------
order = ["Conventional picking", "Conventional picking + 20 cores", "Supervised (Site A only)",
         "Supervised + 20 cores", "Physics-supervised", "Physics-supervised + 20 cores",
         "Oracle (2000 labelled Site B scans)"]
ours = {"Physics-supervised", "Physics-supervised + 20 cores"}
B = M["B"]
panels = [("h1_mae_mm", "Asphalt thickness error (mm)"),
          ("h2_mae_mm", "Base thickness error (mm)"),
          ("e2_mape_pct", "Base permittivity error (%)")]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
y = np.arange(len(order))[::-1]
for ax, (key, title) in zip(axes, panels):
    vmax = max(B[n].get(key, 0) for n in order)
    for yi, n in zip(y, order):
        v = B[n].get(key)
        if v is None:
            ax.text(0.5, yi, "not estimated", va="center", fontsize=8, color=INK2, style="italic")
            continue
        c = BLUE if n in ours else (BASE_GRAY if not n.startswith("Oracle") else "#dcdcdc")
        ax.barh(yi, v, height=0.62, color=c, edgecolor="white", linewidth=2)
        ax.text(v + vmax * 0.02, yi, f"{v:.0f}" if v >= 10 else f"{v:.1f}", va="center", fontsize=8.5, color=INK)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlim(0, vmax * 1.18)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(y); axes[0].set_yticklabels(order)
for lbl in axes[0].get_yticklabels():
    if lbl.get_text() in ours:
        lbl.set_color(INK); lbl.set_fontweight("bold")
fig.suptitle("Site B test set (300 B-scans, 19,200 traces): lower is better",
             x=0.01, ha="left", fontsize=11, color=INK)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label="Physics-supervised (this project)"),
                    Patch(color=BASE_GRAY, label="Baselines"),
                    Patch(color="#dcdcdc", label="Upper bound (needs full Site B labels)")],
           loc="lower left", bbox_to_anchor=(0.01, -0.08), ncol=3, frameon=False, fontsize=8.5)
fig.savefig(os.path.join(FIG, "fig2_site_b_errors.png"))
plt.close(fig)

# ---- Figure 3: one Site B line, interface depths ---------------------------
D = np.load(os.path.join(RES, "preds_B.npz"))
i = 0
x = np.arange(D["true_h1"].shape[1]) * DX
show = [("Supervised (Site A only)", ORANGE), ("Conventional picking + 20 cores", AQUA),
        ("Physics-supervised + 20 cores", BLUE)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, (title, f) in zip(axes, [("Bottom of asphalt", lambda h1, h2: h1),
                                 ("Bottom of base", lambda h1, h2: h1 + h2)]):
    true = f(D["true_h1"][i], D["true_h2"][i]) * 1000
    ax.plot(x, true, color=INK, lw=2.5, label="Truth")
    for name, c in show:
        ax.plot(x, f(D[f"{name}|h1"][i], D[f"{name}|h2"][i]) * 1000, color=c, lw=2, label=name)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("Distance along survey line (m)")
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
axes[0].set_ylabel("Depth below surface (mm)")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8.5)
fig.suptitle("Example Site B survey line (not seen in training)", x=0.01, ha="left", fontsize=11)
fig.savefig(os.path.join(FIG, "fig3_example_line.png"))
plt.close(fig)
print("figures written")
