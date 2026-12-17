"""Differentiable forward model for air-coupled GPR over a layered pavement.

The model is a 1D layered-earth convolution model applied trace by trace:
each interface produces a Ricker wavelet whose two-way travel time follows
from layer thickness and permittivity, and whose amplitude follows from
normal-incidence reflection/transmission coefficients and a simple
exponential attenuation. Everything is written in PyTorch so gradients
flow from a simulated B-scan back to the layer parameters.

Units: thickness in metres, time in nanoseconds, frequency in GHz.
"""
import math
import torch

C0 = 0.2998  # speed of light in m/ns


class GPRConfig:
    """Acquisition settings shared by the simulator and the physics loss."""

    def __init__(self, nt=256, t_max=20.0, f0=1.0, t_air=2.0, alpha=0.03):
        self.nt = nt              # samples per trace
        self.t_max = t_max        # time window (ns)
        self.f0 = f0              # antenna centre frequency (GHz)
        self.t_air = t_air        # two-way time antenna -> surface (ns)
        self.alpha = alpha        # attenuation (1/ns of two-way time), assumed calibrated
        self.dt = t_max / nt

    def time_axis(self, device=None):
        return torch.arange(self.nt, device=device, dtype=torch.float32) * self.dt


def ricker(tau, f0):
    a = (math.pi * f0 * tau) ** 2
    return (1.0 - 2.0 * a) * torch.exp(-a)


def interface_times_and_amplitudes(h1, h2, e1, e2, e3, cfg):
    """Return two-way times (..., 3) and amplitudes (..., 3) of the
    surface, asphalt/base and base/subgrade reflections."""
    n1, n2, n3 = torch.sqrt(e1), torch.sqrt(e2), torch.sqrt(e3)
    r0 = (1.0 - n1) / (1.0 + n1)          # air -> asphalt
    r1 = (n1 - n2) / (n1 + n2)            # asphalt -> base
    r2 = (n2 - n3) / (n2 + n3)            # base -> subgrade

    dt1 = 2.0 * h1 * n1 / C0
    dt2 = 2.0 * h2 * n2 / C0
    t0 = torch.full_like(h1, cfg.t_air)
    t1 = t0 + dt1
    t2 = t1 + dt2

    T0 = 1.0 - r0 ** 2                    # two-way transmission through surface
    T1 = 1.0 - r1 ** 2
    a0 = r0
    a1 = T0 * r1 * torch.exp(-cfg.alpha * dt1)
    a2 = T0 * T1 * r2 * torch.exp(-cfg.alpha * (dt1 + dt2))

    times = torch.stack([t0, t1, t2], dim=-1)
    amps = torch.stack([a0, a1, a2], dim=-1)
    return times, amps


def simulate(params, cfg):
    """params: dict of tensors h1,h2,e1,e2,e3 each shaped (B, nx).
    Returns noise-free B-scans shaped (B, 1, nt, nx)."""
    times, amps = interface_times_and_amplitudes(
        params["h1"], params["h2"], params["e1"], params["e2"], params["e3"], cfg)
    t = cfg.time_axis(device=times.device)                     # (nt,)
    tau = t.view(1, 1, 1, -1) - times.unsqueeze(-1)             # (B, nx, 3, nt)
    traces = (amps.unsqueeze(-1) * ricker(tau, cfg.f0)).sum(dim=2)  # (B, nx, nt)
    return traces.transpose(1, 2).unsqueeze(1)                  # (B, 1, nt, nx)
