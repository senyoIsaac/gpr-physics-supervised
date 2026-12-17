"""Training loops: supervised, label fine-tuning and physics-supervised adaptation."""
import time
import torch
import torch.nn.functional as F
from .forward import simulate
from .model import to_unit, from_unit


def _batches(n, bs, g):
    while True:
        perm = torch.randperm(n, generator=g)
        for i in range(0, n - bs + 1, bs):
            yield perm[i:i + bs]


def envelope(x, k):
    """Smoothed energy envelope along time; tolerant to small time shifts."""
    e = F.avg_pool2d(x ** 2, (k, 1), stride=1, padding=(k // 2, 0))
    return torch.sqrt(e + 1e-8)


def physics_loss(model, scan, cfg):
    """Misfit between the observed scan and the scan re-simulated from the
    network's own predictions. Needs no labels."""
    u = model(scan)
    sim = simulate(from_unit(u), cfg)
    scale = scan.pow(2).mean()
    loss = (sim - scan).pow(2).mean() / scale
    for k in (9, 25):  # ~0.7 ns and ~2 ns envelopes widen the basin of attraction
        loss = loss + (envelope(sim, k) - envelope(scan, k)).pow(2).mean() / scale
    smooth = (u[..., 1:] - u[..., :-1]).pow(2).mean()  # layers vary smoothly along the line
    return loss + 10.0 * smooth


def supervised_loss(model, scan, params, mask=None):
    err = (model(scan) - to_unit(params)).pow(2)        # (B, 5, nx)
    if mask is None:
        return err.mean()
    m = mask.unsqueeze(1).expand_as(err)
    return (err * m).sum() / m.sum()


def train_supervised(model, X, P, steps, bs=32, lr=1e-3, seed=0, log=print, tag="sup"):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    it = _batches(X.shape[0], bs, g)
    t0 = time.time()
    for s in range(steps):
        idx = next(it)
        loss = supervised_loss(model, X[idx], {k: v[idx] for k, v in P.items()})
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % 100 == 0 or s == steps - 1:
            log(f"[{tag}] step {s} loss {loss.item():.5f} ({time.time()-t0:.0f}s)")
    return model


def adapt(model, XA, PA, XB, steps, cfg, cores=None, use_physics=True, w_replay=1.0,
          w_core=1.0, bs=16, lr=2e-4, seed=0, log=print, tag="adapt"):
    """Fine-tune on Site B.

    XA, PA : labelled Site A data, replayed so the network keeps what it knew.
    XB     : unlabelled Site B scans (physics loss).
    cores  : optional (Xc, Pc, mask) with a few labelled traces from Site B.
    """
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    itA = _batches(XA.shape[0], bs, g)
    itB = _batches(XB.shape[0], bs, g)
    t0 = time.time()
    for s in range(steps):
        iA = next(itA)
        loss = w_replay * supervised_loss(model, XA[iA], {k: v[iA] for k, v in PA.items()})
        parts = {"replay": loss.item()}
        if use_physics:
            lp = physics_loss(model, XB[next(itB)], cfg)
            loss = loss + lp
            parts["phys"] = lp.item()
        if cores is not None:
            Xc, Pc, Mc = cores
            lc = supervised_loss(model, Xc, Pc, Mc)
            loss = loss + w_core * lc
            parts["core"] = lc.item()
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 100 == 0 or s == steps - 1:
            log(f"[{tag}] step {s} " + " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                + f" ({time.time()-t0:.0f}s)")
    return model

