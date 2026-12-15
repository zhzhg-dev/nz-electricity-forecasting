"""Offline only: export V4's fixed N-HiTS ensemble without serializing Python objects."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from src.config import PATHS
from src.models.demand_v2 import SLOT, read_series
from src.models.v4_deep import BATCH, EPOCHS, SCALE, SEEDS, THREADS, fit, prepare
from src.models.v4_deep_data import LEADS, calendar, splits

SOURCE = PATHS.root/"data/snapshots/uni_demand_2023_2025.csv.gz"
RECIPE = PATHS.reports/"v4_deep.json"
WEIGHTS = PATHS.models/"v5_nhits.npz"


def run():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    recipe = json.loads(RECIPE.read_text())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != recipe["sha256"][SOURCE.name]:
        raise ValueError("Training snapshot has changed")
    if (BATCH, EPOCHS, SCALE) != (512, 8, 100.):
        raise ValueError("Training protocol changed")
    series = read_series(SOURCE).asfreq(SLOT)
    train, valid = splits(series)
    if (len(train), len(valid)) != (recipe["training_origins"], recipe["validation_origins"]):
        raise ValueError("Training or validation cohort mismatch")
    grid = pd.date_range(series.index[0], periods=len(series) + max(LEADS), freq=SLOT)
    clock = calendar(grid)
    data = [prepare(series.to_numpy(), clock, idx, labelled=True) for idx in (train, valid)]
    arrays = {}
    for seed, record in zip(SEEDS, recipe["nhits"]["members"], strict=True):
        net, info = fit("nhits", recipe["nhits"]["params"], *data, seed, EPOCHS)
        if info["seed"] != record["seed"] or info["best_epoch"] != record["best_epoch"]:
            raise ValueError("Refit changed the selected epoch; do not replace the released model")
        for name, parameter in net.named_parameters():
            arrays[f"{seed}.{name}"] = parameter.detach().cpu().numpy()
    np.savez_compressed(WEIGHTS, **arrays)
    print("Numerical weights exported. Run python -m src.v5.nhits --certify for parity.")


if __name__ == "__main__":
    run()
