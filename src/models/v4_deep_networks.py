"""CPU-sized, residual adaptations; these are not the authors' implementations."""
import torch
from torch import nn
from torch.nn.functional import interpolate

from src.models.demand_v2 import HORIZON_STEPS
from src.models.v4_deep_data import LOOKBACK

N = len(HORIZON_STEPS)


class MultiRateBlock(nn.Module):
    def __init__(self, known, width, dropout, pool, knots, backcast):
        super().__init__()
        self.pool = pool
        self.knots = knots
        self.net = nn.Sequential(
            nn.Linear(LOOKBACK // pool + N * known, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, knots + (LOOKBACK // pool if backcast else 0)),
        )

    def forward(self, past, known):
        pooled = past.view(len(past), -1, self.pool).mean(dim=2)
        coefficients = self.net(torch.cat([pooled, known.flatten(1)], 1))
        # Interpolate over physical lead times (1..48), not four equally spaced outputs.
        curve = interpolate(coefficients[:, None, :self.knots], size=max(HORIZON_STEPS),
                            mode="linear", align_corners=True)
        back = coefficients[:, self.knots:]
        return curve[:, 0], back


class NHiTS(nn.Module):
    """Coarse-to-fine residual blocks and interpolated backcast/forecast knots."""

    def __init__(self, known, width, dropout, pool):
        super().__init__()
        self.coarse = MultiRateBlock(known, width, dropout, pool, 4, True)
        self.fine = MultiRateBlock(known, width, dropout, 2, 17, False)
        self.register_buffer("index", torch.tensor(HORIZON_STEPS) - 1)

    def forward(self, past, known):
        coarse, back = self.coarse(past, known)
        backcast = interpolate(back[:, None], size=LOOKBACK, mode="linear", align_corners=True)
        fine, _ = self.fine(past - backcast[:, 0], known)
        return (coarse + fine).index_select(1, self.index)


class PatchTST(nn.Module):
    """Univariate seven-day patch attention with target-specific feature fusion."""

    def __init__(self, known, width, dropout, patch):
        super().__init__()
        self.patch = patch
        count = LOOKBACK // patch
        self.project = nn.Linear(patch, width)
        self.position = nn.Parameter(torch.randn(count, width) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(
            width, 2, 2 * width, dropout, activation="gelu", batch_first=True
        )
        self.direct = nn.Linear(width * count, N * 8)
        self.head = nn.Sequential(
            nn.Linear(known + 8, 48), nn.GELU(), nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1),
        )

    def forward(self, past, known):
        sequence = past.view(len(past), -1, self.patch)
        latent = self.encoder(self.project(sequence) + self.position)
        features = self.direct(latent.flatten(1)).view(len(past), N, 8)
        return self.head(torch.cat([features, known], dim=2)).squeeze(-1)
