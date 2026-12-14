"""Small supervised residual forecasters. See docs/deep_study.md for paper deltas."""

import torch
from torch import nn

from src.models.demand_v2 import HORIZON_STEPS

LOOKBACK = 48
LEADS = len(HORIZON_STEPS)
PAST = 3
KNOWN = 8
WIDTH = 16
HEADS = 2
DROPOUT = 0.1


class PatchTST(nn.Module):
    """Shared independent patch encoder; late fusion with known target-time features."""

    def __init__(self):
        super().__init__()
        self.patch, self.stride = 8, 4
        count = 1 + (LOOKBACK - self.patch) // self.stride
        self.project = nn.Linear(self.patch, WIDTH)
        self.position = nn.Parameter(torch.randn(count, WIDTH) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(
            WIDTH, HEADS, 2 * WIDTH, DROPOUT, activation="gelu", batch_first=True
        )
        self.flatten = nn.Linear(count * WIDTH, LEADS * 4)
        self.head = nn.Sequential(
            nn.Linear(PAST * 4 + KNOWN, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, past, known):
        # Fold variables into the batch. No channel can attend to another.
        patches = past.transpose(1, 2).unfold(-1, self.patch, self.stride).flatten(0, 1)
        encoded = self.encoder(self.project(patches) + self.position)
        states = self.flatten(encoded.flatten(1)).view(len(past), PAST, LEADS, 4)
        inputs = torch.cat([states.transpose(1, 2).flatten(2), known], dim=-1)
        return self.head(inputs).squeeze(-1)


class Gate(nn.Module):
    """Dropout, gated linear unit, residual addition and normalization."""

    def __init__(self, size=WIDTH):
        super().__init__()
        self.glu = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(size, 2 * size), nn.GLU())
        self.norm = nn.LayerNorm(size)

    def forward(self, x, skip):
        return self.norm(skip + self.glu(x))


class GRN(nn.Module):
    def __init__(self, inputs=WIDTH, outputs=WIDTH):
        super().__init__()
        self.skip = nn.Identity() if inputs == outputs else nn.Linear(inputs, outputs)
        self.hidden = nn.Sequential(nn.Linear(inputs, WIDTH), nn.ELU(), nn.Linear(WIDTH, outputs))
        self.gate = Gate(outputs)

    def forward(self, x):
        return self.gate(self.hidden(x), self.skip(x))


class VariableSelection(nn.Module):
    """Time-varying softmax weights over separately transformed continuous variables."""

    def __init__(self, variables):
        super().__init__()
        self.embed = nn.ModuleList(nn.Linear(1, WIDTH) for _ in range(variables))
        self.transform = nn.ModuleList(GRN() for _ in range(variables))
        self.weights = GRN(variables * WIDTH, variables)

    def forward(self, x):
        embedded = [layer(value) for layer, value in zip(self.embed, x.split(1, dim=-1))]
        weights = self.weights(torch.cat(embedded, dim=-1)).softmax(dim=-1)
        values = torch.stack([layer(v) for layer, v in zip(self.transform, embedded)], dim=-2)
        return (values * weights.unsqueeze(-1)).sum(dim=-2)


class InterpretableAttention(nn.Module):
    """Decoder queries only; head-specific Q/K, shared values, mean attention."""

    def __init__(self):
        super().__init__()
        self.dim = WIDTH // HEADS
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, self.dim, bias=False)
        self.out = nn.Linear(self.dim, WIDTH, bias=False)
        future = torch.ones(LEADS, LOOKBACK + LEADS, dtype=torch.bool).triu(LOOKBACK + 1)
        self.register_buffer("future", future)

    def forward(self, x):
        q = self.query(x[:, -LEADS:]).view(len(x), LEADS, HEADS, self.dim)
        k = self.key(x).view(len(x), -1, HEADS, self.dim)
        logits = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-2, -1) / self.dim**0.5
        weights = logits.masked_fill(self.future, -torch.inf).softmax(dim=-1).mean(dim=1)
        return self.out(weights @ self.value(x))


class TemporalFusionTransformer(nn.Module):
    """Single region (no static inputs), sparse decoder, median-only output."""

    def __init__(self):
        super().__init__()
        self.past = VariableSelection(PAST)
        self.known = VariableSelection(KNOWN)
        self.encoder = nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.decoder = nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.local = Gate()
        self.enrichment = GRN()
        self.attention = InterpretableAttention()
        self.attention_gate = Gate()
        self.feedforward = GRN()
        self.output_gate = Gate()
        self.head = nn.Linear(WIDTH, 1)

    def forward(self, past, known):
        past, known = self.past(past), self.known(known)
        encoded, state = self.encoder(past)
        decoded, _ = self.decoder(known, state)
        local = self.local(torch.cat([encoded, decoded], dim=1), torch.cat([past, known], dim=1))
        enriched = self.enrichment(local)
        fused = self.attention_gate(self.attention(enriched), enriched[:, -LEADS:])
        output = self.output_gate(self.feedforward(fused), local[:, -LEADS:])
        return self.head(output).squeeze(-1)
