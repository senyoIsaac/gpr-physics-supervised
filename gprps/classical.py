"""Conventional GPR pavement interpretation, used as a baseline.

A deliberately fair version of standard practice:
1. Stack 5 neighbouring traces to suppress random noise.
2. Surface-reflection method: asphalt permittivity from the calibrated
   surface amplitude, n1 = (1 - r0) / (1 + r0).
3. Subtract the surface pulse (reference-wavelet subtraction), so a thin
   asphalt layer is not hidden in the surface reflection.
4. Take the two most prominent envelope peaks below the surface as the
   asphalt/base and base/subgrade interfaces (sorted by time).
5. Convert time to depth: layer 1 with the estimated n1, layer 2 with a
   nominal base permittivity (no core available).
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert, find_peaks
from .forward import C0, ricker
import torch


def interpret(scan, cfg, e2_nominal=7.5, defaults=(0.10, 0.23)):
    """scan: (nt, nx) numpy array. Returns dict of (nx,) arrays h1, h2, e1."""
    nt, nx = scan.shape
    t = np.arange(nt) * cfg.dt
    stacked = uniform_filter1d(scan, size=5, axis=1, mode="nearest")
    h1 = np.zeros(nx); h2 = np.zeros(nx); e1 = np.zeros(nx); dt2 = np.full(nx, np.nan)
    for i in range(nx):
        tr = stacked[:, i].copy()
        win = t < cfg.t_air + 0.6
        i0 = np.argmax(np.abs(tr) * win)
        # sub-sample surface time by parabolic interpolation
        y0, y1, y2 = tr[i0 - 1], tr[i0], tr[i0 + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
        t0 = t[i0] + d * cfg.dt
        r0 = np.clip(y1 - 0.25 * (y0 - y2) * d, -0.9, -0.01)
        n1 = (1 - r0) / (1 + r0)
        e1[i] = n1 ** 2
        tr -= r0 * ricker(torch.tensor(t - t0), cfg.f0).numpy()
        env = np.abs(hilbert(tr))
        start = int((t0 + 0.3) / cfg.dt)
        noise = np.median(env[int(0.8 * nt):])
        pk, pr = find_peaks(env[start:], prominence=4 * noise)
        order = np.argsort(pr["prominences"])[::-1][:2]
        pk = np.sort(pk[order]) + start
        if len(pk) >= 1:
            h1[i] = (t[pk[0]] - t0) * C0 / (2 * n1)
        else:
            h1[i] = defaults[0]
        if len(pk) >= 2:
            dt2[i] = t[pk[1]] - t[pk[0]]
            h2[i] = dt2[i] * C0 / (2 * np.sqrt(e2_nominal))
        else:
            h2[i] = defaults[1]
    return {"h1": h1, "h2": h2, "e1": e1, "dt2": dt2}


def calibrate_e2(scans, h2_true, mask, cfg):
    """Core calibration: base permittivity from cores of known thickness.
    scans (n, nt, nx), h2_true (n, nx), mask (n, nx) marks cored traces."""
    vals = []
    for s, h, m in zip(scans, h2_true, mask):
        dt2 = interpret(s, cfg)["dt2"]
        for j in np.where(m > 0)[0]:
            if np.isfinite(dt2[j]):
                vals.append((C0 * dt2[j] / (2 * h[j])) ** 2)
    return float(np.median(vals))
