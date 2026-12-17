"""CNN that maps a B-scan to per-trace layer parameters.

Outputs are squashed into broad physical bounds (wider than either site),
so the network is never forced to stay inside the training distribution.
"""
import torch
import torch.nn as nn

BOUNDS = {"h1": (0.02, 0.40), "h2": (0.05, 0.70),
          "e1": (2.0, 35.0), "e2": (2.0, 35.0), "e3": (2.0, 35.0)}
NAMES = list(BOUNDS)
LOG = {"e1", "e2", "e3"}  # permittivities are mapped on a log scale


def to_unit(p):
    """Physical params -> [0,1] coordinates (used for the supervised loss)."""
    out = []
    for k in NAMES:
        lo, hi = BOUNDS[k]
        v = p[k]
        if k in LOG:
            v, lo, hi = torch.log(v), torch.log(torch.tensor(lo)), torch.log(torch.tensor(hi))
        out.append((v - lo) / (hi - lo))
    return torch.stack(out, dim=1)  # (B, 5, nx)


def from_unit(u):
    p = {}
    for i, k in enumerate(NAMES):
        lo, hi = BOUNDS[k]
        if k in LOG:
            lo, hi = torch.log(torch.tensor(lo)), torch.log(torch.tensor(hi))
            p[k] = torch.exp(lo + (hi - lo) * u[:, i])
        else:
            p[k] = lo + (hi - lo) * u[:, i]
    return p


class LayerNet(nn.Module):
    def __init__(self, nt=256, width=32):
        super().__init__()
        act = nn.GELU
        self.enc = nn.Sequential(
            nn.Conv2d(1, width, (9, 3), padding=(4, 1)), act(),
            nn.Conv2d(width, width, (9, 3), stride=(2, 1), padding=(4, 1)), act(),
            nn.Conv2d(width, 2 * width, (7, 3), stride=(2, 1), padding=(3, 1)), act(),
            nn.Conv2d(2 * width, 2 * width, (7, 3), stride=(2, 1), padding=(3, 1)), act(),
            nn.Conv2d(2 * width, 2 * width, (5, 3), stride=(2, 1), padding=(2, 1)), act(),
        )
        t_out = nt // 16
        self.head = nn.Sequential(
            nn.Conv1d(2 * width * t_out, 256, 5, padding=2), act(),
            nn.Conv1d(256, 128, 5, padding=2), act(),
            nn.Conv1d(128, len(NAMES), 1),
        )

    def forward(self, scan):
        z = self.enc(scan * 10.0)                # (B, C, T', nx)
        B, C, T, X = z.shape
        z = z.reshape(B, C * T, X)               # keep absolute time position
        return torch.sigmoid(self.head(z))       # (B, 5, nx) in [0,1]
