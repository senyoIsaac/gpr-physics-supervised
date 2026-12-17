"""Synthetic survey generator for two 'sites' with different ground conditions.

Site A plays the role of a historic, fully labelled survey (dry, standard
materials). Site B is a new survey in wetter, different materials: higher
permittivities, thicker layers, more noise and more clutter. A model that
only learned Site A's patterns has to extrapolate to Site B.

Each B-scan is 64 traces at 5 cm spacing. Layer thicknesses vary smoothly
along the line; permittivities vary slightly. Clutter = small diffraction
hyperbolas from stones in the base layer, which the physics model does NOT
include (deliberate model error).
"""
import math
import torch
from .forward import simulate, ricker, C0

NX = 64
DX = 0.05  # m between traces

SITES = {
    "A": dict(e1=(4.0, 6.0), e2=(6.0, 9.0), e3=(9.0, 14.0),
              h1=(0.06, 0.15), h2=(0.15, 0.32),
              noise=0.008, n_clutter=(0, 3), clutter_amp=0.015),
    "B": dict(e1=(5.5, 7.5), e2=(9.0, 12.0), e3=(14.0, 24.0),
              h1=(0.10, 0.20), h2=(0.25, 0.40),
              noise=0.015, n_clutter=(2, 6), clutter_amp=0.025),
}

PARAM_NAMES = ["h1", "h2", "e1", "e2", "e3"]


def _u(lo, hi, shape, g):
    return lo + (hi - lo) * torch.rand(shape, generator=g)


def _smooth_profile(mean, rel_amp, B, g):
    """Smooth lateral variation: mean * (1 + sum of 3 random sinusoids)."""
    x = torch.arange(NX, dtype=torch.float32) / NX
    prof = torch.zeros(B, NX)
    for _ in range(3):
        k = _u(0.5, 3.0, (B, 1), g)
        ph = _u(0, 2 * math.pi, (B, 1), g)
        a = _u(0, rel_amp, (B, 1), g)
        prof += a * torch.sin(2 * math.pi * k * x + ph)
    return mean.unsqueeze(1) * (1.0 + prof)


def sample_params(site, B, g):
    s = SITES[site]
    p = {}
    for name in ["h1", "h2"]:
        p[name] = _smooth_profile(_u(*s[name], (B,), g), 0.12, B, g)
    for name in ["e1", "e2", "e3"]:
        p[name] = _smooth_profile(_u(*s[name], (B,), g), 0.02, B, g)
    p["h1"] = p["h1"].clamp(min=0.04)
    p["h2"] = p["h2"].clamp(min=0.08)
    return p


def _clutter(p, site, cfg, g):
    """Diffraction hyperbolas from point scatterers inside the base layer."""
    s = SITES[site]
    B = p["h1"].shape[0]
    t = cfg.time_axis()
    x = torch.arange(NX, dtype=torch.float32) * DX
    out = torch.zeros(B, NX, cfg.nt)
    for b in range(B):
        n = int(torch.randint(s["n_clutter"][0], s["n_clutter"][1] + 1, (1,), generator=g))
        for _ in range(n):
            i0 = int(torch.randint(0, NX, (1,), generator=g))
            n1, n2 = p["e1"][b, i0].sqrt(), p["e2"][b, i0].sqrt()
            depth_in_base = float(_u(0.2, 0.8, (1,), g)) * p["h2"][b, i0]
            t_top = cfg.t_air + 2 * p["h1"][b, i0] * n1 / C0
            # straight-ray hyperbola in the base layer (good enough for clutter)
            dist = torch.sqrt(depth_in_base ** 2 + (x - x[i0]) ** 2)
            t_x = t_top + 2 * dist * n2 / C0
            amp = s["clutter_amp"] * float(_u(0.5, 1.0, (1,), g)) * (1 if torch.rand(1, generator=g) > 0.5 else -1)
            fall = torch.exp(-((x - x[i0]) / 0.4) ** 2)
            out[b] += amp * fall.unsqueeze(1) * ricker(t.view(1, -1) - t_x.view(-1, 1), cfg.f0)
    return out.transpose(1, 2).unsqueeze(1)


def make_dataset(site, B, cfg, seed):
    g = torch.Generator().manual_seed(seed)
    p = sample_params(site, B, g)
    clean = simulate(p, cfg)
    scan = clean + _clutter(p, site, cfg, g) + SITES[site]["noise"] * torch.randn(clean.shape, generator=g)
    return scan, p
