# Physics-supervised GPR inversion for pavement layers

**A small, fully reproducible study: can a neural network learn to read ground-penetrating radar (GPR) at a new site, using the physics of wave reflection instead of new labels?**

On a synthetic benchmark, physics supervision brought a network trained at one site to near-oracle accuracy at a second site with different materials. That took 600 adaptation steps and no labels from the new site:

| Site B (new ground), 19,200 test traces | Asphalt thickness error | Base thickness error |
|---|---|---|
| Network trained on Site A only | 32.4 mm | 69.2 mm |
| Conventional picking + 20 cores | 6.9 mm | 29.7 mm |
| **Physics-supervised (0 Site B labels)** | **2.3 mm** | **9.1 mm** |
| Oracle (2,000 labelled Site B scans) | 2.1 mm | 4.6 mm |

A stress test shows the limit: when the assumed antenna wavelet is wrong, most of the advantage disappears (see [Where it breaks](#where-it-breaks)). That failure mode is the research question this project points to.

*Author: Isaac Senyoh · This mini-project accompanies my application to the Physical AI for the Built World studentship (CIRI, University of Galway).*

---

## Motivation

I have operated GPR for a runway thickness assessment at Kotoka International Airport. Scans are fast to collect, but turning them into trustworthy thicknesses still depends on manual picking and on cores to calibrate wave velocity. Deep learning can automate the picking. However, a network trained on one site learns that site's materials, and it fails quietly on new ground. This project tests whether a differentiable physics model can close that gap.

## Setup

![Site A and Site B B-scans](figures/fig1_sites.png)

- **Ground model.** Three layers: asphalt, granular base and subgrade. Each layer has its own thickness and permittivity, varying smoothly along a 3.2 m survey line (64 traces).
- **GPR model** (`gprps/forward.py`). 1 GHz air-coupled antenna; normal-incidence reflection and transmission coefficients; two-way travel times; exponential attenuation; Ricker wavelet. It is written in PyTorch, so it is **differentiable**: gradients flow from a simulated scan back to the layer properties.
- **Two sites** (`gprps/data.py`):
  - **Site A** (dry, standard materials) is the labelled "historic" survey.
  - **Site B** has higher permittivities, thicker layers, twice the noise and more clutter.
  - Both include diffraction hyperbolas from stones in the base. The physics model does **not** include these, so the method never sees a perfect match to its own assumptions.
- **Network** (`gprps/model.py`). A 1.7M-parameter CNN maps a B-scan to five values for every trace: asphalt and base thickness, plus asphalt, base and subgrade permittivity. Outputs are bounded to a wide physical range, not to Site A's range.

## Methods compared

| Method | Uses Site B labels? | Idea |
|---|---|---|
| Conventional picking | No | Standard practice, implemented carefully (`gprps/classical.py`). It stacks neighbouring traces, gets asphalt permittivity from the surface reflection, subtracts the surface pulse, then picks peaks. Base depth uses a nominal permittivity of 7.5. |
| Conventional + 20 cores | 20 traces | The same method, with base permittivity calibrated from 20 cores (fitted value: 11.08). |
| Supervised (Site A only) | No | CNN trained on 2,000 labelled Site A scans. |
| Supervised + 20 cores | 20 traces | The same CNN fine-tuned on the cores (plus Site A replay). |
| **Physics-supervised** | **No** | The same CNN adapted on 400 **unlabelled** Site B scans. The loss is the misfit between each observed scan and the scan re-simulated from the network's own prediction, plus Site A replay and a lateral-smoothness term. |
| **Physics-supervised + 20 cores** | 20 traces | Both signals combined. |
| Oracle | 2,000 scans | CNN trained directly on labelled Site B data, as an upper bound. |

The physics loss (`gprps/train.py`) compares raw waveforms and smoothed energy envelopes at two widths (about 0.7 ns and 2 ns). The envelopes widen the basin of attraction, which reduces cycle-skipping when the initial prediction is off by more than half a wavelength.

## Results

![Site B errors](figures/fig2_site_b_errors.png)

**Site B test set** (300 B-scans × 64 traces; MAE for thickness, mean absolute % error for permittivity):

| Method | Asphalt h (mm) | Base h (mm) | Asphalt ε (%) | Base ε (%) | Subgrade ε (%) |
|---|---|---|---|---|---|
| Conventional picking | 6.9 | 64.8 | 2.4 | – | – |
| Conventional + 20 cores | 6.9 | 29.7 | 2.4 | – | – |
| Supervised (Site A only) | 32.4 | 69.2 | 5.4 | 14.3 | 33.4 |
| Supervised + 20 cores | 8.2 | 18.8 | 3.4 | 4.2 | 6.5 |
| **Physics-supervised** | **2.3** | **9.1** | **2.3** | **4.9** | **9.2** |
| **Physics-supervised + 20 cores** | **2.2** | **7.8** | **2.0** | **3.8** | **7.5** |
| Oracle (2,000 labelled Site B scans) | 2.1 | 4.6 | 1.2 | 1.7 | 2.5 |

**Site A test set** (the training site):

| Method | Asphalt h (mm) | Base h (mm) | Asphalt ε (%) | Base ε (%) | Subgrade ε (%) |
|---|---|---|---|---|---|
| Conventional picking | 9.0 | 13.8 | 1.3 | – | – |
| Supervised (Site A only) | 1.9 | 4.2 | 1.0 | 1.3 | 1.8 |
| Physics-supervised | 5.3 | 11.5 | 2.9 | 3.7 | 4.0 |

What the numbers say:

1. **A purely data-driven network does not transfer.** It is the best method on Site A (1.9 mm), and on Site B it is worse than hand picking.
2. **Physics supervision recovers almost all of the loss without labels.** On Site B it cuts base-thickness error from 69 mm to 9 mm, against 4.6 mm for the oracle. The gain comes from the physics, not just from fine-tuning: the same fine-tuning with 20 labelled cores and no physics reaches only 18.8 mm.
3. **It also estimates what conventional practice cannot.** It recovers base and subgrade permittivity, the quantities that track moisture.
4. **There is a trade-off.** After adaptation, the model is less accurate on Site A (11.5 mm vs 4.2 mm for base thickness). Keeping one model that works across sites, rather than one model per site, is an open problem.

![Example line](figures/fig3_example_line.png)

*One Site B test line (the first in the test set, not hand-picked). Conventional picking jumps in places, most likely where stones in the base produce stronger peaks than the interface itself. The physics-supervised profile follows the truth.*

## Where it breaks

Everything above assumes the physics model knows the antenna's wavelet exactly. In `experiments/stress_wavelet.py`, Site B data are generated with a **0.85 GHz** wavelet while the physics loss still assumes **1.0 GHz**:

| Site B with wrong wavelet assumed | Asphalt h (mm) | Base h (mm) |
|---|---|---|
| Supervised (Site A only) | 49.1 | 93.3 |
| Conventional picking (no cores) | 6.7 | 63.3 |
| Physics-supervised | 12.5 | 37.5 |

Physics supervision still beats conventional picking for the base layer (37.5 vs 63.3 mm) and still uses no labels. It is now worse for the asphalt, though, and far from the 9 mm achieved with the correct physics. **The method is only as trustworthy as its forward model.** This is the direction I would take in a PhD:

- learn the wavelet and other system parameters jointly with the subsurface;
- replace the 1D model with a fast neural surrogate of full-wave FDTD simulation (e.g. gprMax), so lateral effects and scattering are part of the physics;
- report calibrated uncertainty, so the model can flag when the physics no longer explains the data.

## Limitations

This is a small feasibility study, not a field-validated method.

- **All data are synthetic.** Training and evaluation both use simulated scans with the same layered physics. The stones and noise in the data are not in the physics model, but the main experiment is still close to an "inverse crime". The wavelet stress test is the first honest step away from that.
- **Physics is 1D and normal-incidence**, applied trace by trace. There are no lateral wave effects, dispersion, antenna coupling or rough interfaces. Attenuation is assumed known.
- **One random seed per method.** Differences of 1–2 mm between the top methods are within run-to-run variation. Differences of tens of millimetres are not.
- **Real data are the next step.** A public dataset or a field survey with cores would test whether these results hold.

## Reproduce

```bash
pip install -r requirements.txt
python experiments/run_experiments.py --quick   # 2-minute pipeline check
python experiments/run_experiments.py           # full run, ~1 h on a 2-core CPU
python experiments/stress_wavelet.py            # ~10 min, needs the checkpoints above
python experiments/make_figures.py
```

The trained checkpoints are included in `results/`, so `run_experiments.py` skips training when they exist and re-evaluates in a few minutes. All data are generated from fixed seeds.

```
gprps/forward.py      differentiable GPR forward model
gprps/data.py         Site A / Site B survey generator (with clutter the physics omits)
gprps/model.py        CNN, output bounds
gprps/train.py        supervised training, physics loss, adaptation loop
gprps/classical.py    conventional picking + core calibration baseline
experiments/          experiment, stress-test and figure scripts
results/              metrics, logs, checkpoints
figures/              README figures
```

## License

MIT
