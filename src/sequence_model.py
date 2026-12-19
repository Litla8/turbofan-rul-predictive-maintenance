"""Step 5 (optional): LSTM sequence model on windows of normalised sensor readings.

    python -m src.sequence_model FD001 --window 50 --epochs 60

The tabular models see hand-made summaries (rolling means, slopes...). The LSTM instead
reads the last `window` cycles of the 14 normalised sensors directly and learns its own
summary. It uses the same fitted FeaturePipeline (sensor selection + per-condition
normalisation from training engines only) and the same engine-level split, so results
are directly comparable with src.train_models.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import load_config
from src.evaluate import regression_report
from src.features import FeaturePipeline, split_units
from src.ingestion import add_test_rul, add_train_rul, load_subset


def set_seed(seed: int):
    np.random.seed(seed); torch.manual_seed(seed)


def make_windows(norm: pd.DataFrame, cols: list[str], window: int, target: str | None, last_only=False):
    """One sample per cycle: the trailing `window` cycles ending at that cycle (front-padded
    with the engine's first reading when fewer cycles exist). Uses past data only."""
    X, y, keys = [], [], []
    for unit, g in norm.groupby("unit", sort=True):
        a = g[cols].to_numpy(np.float32)
        if len(a) < window:
            a_pad = np.vstack([np.repeat(a[:1], window - len(a), axis=0), a])
        else:
            a_pad = a
        offset = len(a_pad) - len(a)
        ends = [len(a) - 1] if last_only else range(len(a))
        for e in ends:
            j = e + offset
            X.append(a_pad[max(0, j - window + 1): j + 1] if j + 1 >= window else
                     np.vstack([np.repeat(a_pad[:1], window - j - 1, axis=0), a_pad[: j + 1]]))
            if target is not None:
                y.append(g[target].iloc[e])
            keys.append((unit, int(g["cycle"].iloc[e])))
    X = np.stack(X)
    y = np.asarray(y, np.float32) if target is not None else None
    return X, y, pd.DataFrame(keys, columns=["unit", "cycle"])


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def predict(model, X, batch=2048):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i:i + batch])).numpy())
    return np.clip(np.concatenate(out), 0, None)


def run(subset: str, cfg: dict, window: int = 50, epochs: int = 60, patience: int = 8, hidden: int = 64) -> dict:
    seed = cfg["split"]["random_seed"]; set_seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    cap, low = cfg["target"]["rul_cap"], cfg["decision"]["failure_window_cycles"]
    train, test, rul = load_subset(subset, cfg["paths"]["raw_dir"])
    train, test = add_train_rul(train), add_test_rul(test, rul)
    tr_units, va_units = split_units(train["unit"], cfg["split"]["validation_fraction"], seed)

    pipe = FeaturePipeline.load(cfg["paths"]["processed_dir"] / f"{subset}_feature_pipeline.json")
    cols = list(pipe.sensors_)
    def prep(df):
        n = pipe.normalise(df.sort_values(["unit", "cycle"]))
        n["rul_capped"] = df.sort_values(["unit", "cycle"])["rul"].clip(upper=cap).to_numpy()
        n["rul"] = df.sort_values(["unit", "cycle"])["rul"].to_numpy()
        if pipe.n_conditions_ > 1:
            for k in range(pipe.n_conditions_):
                n[f"cond_{k}"] = (n["condition"] == k).astype(float)
        return n
    feat_cols = cols + ([f"cond_{k}" for k in range(pipe.n_conditions_)] if pipe.n_conditions_ > 1 else [])
    ntr = prep(train[train.unit.isin(tr_units)]); nva = prep(train[train.unit.isin(va_units)]); nte = prep(test)

    Xtr, ytr, _ = make_windows(ntr, feat_cols, window, "rul_capped")
    Xva, yva, kva = make_windows(nva, feat_cols, window, "rul_capped")
    Xte, _, kte = make_windows(nte, feat_cols, window, None, last_only=True)
    yte = nte.groupby("unit")["rul"].last().loc[kte.unit].to_numpy()

    model = LSTMRegressor(len(feat_cols), hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best, best_state, wait, history = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            opt.zero_grad(); loss = loss_fn(model(Xt[idx]), yt[idx]); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        val_rmse = float(np.sqrt(np.mean((predict(model, Xva) - yva) ** 2)))
        sched.step(val_rmse); history.append(round(val_rmse, 3))
        if val_rmse < best - 1e-3:
            best, wait = val_rmse, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    pv, pt = predict(model, Xva), predict(model, Xte)

    res = {"subset": subset, "window": window, "hidden": hidden, "epochs_run": len(history),
           "best_epoch": int(np.argmin(history)) + 1, "train_seconds": round(time.time() - t0, 1),
           "val_rmse_history": history,
           "val_capped": regression_report(yva, pv, low),
           "test_official": regression_report(yte, pt, low),
           "test_capped": regression_report(np.minimum(yte, cap), pt, low)}
    models_dir = cfg["paths"]["models_dir"]; models_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "features": feat_cols, "window": window, "hidden": hidden},
               models_dir / f"lstm_rul_{subset}.pt")
    out = cfg["paths"]["reports_dir"] / "metrics"; out.mkdir(parents=True, exist_ok=True)
    (out / f"lstm_{subset}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame({"unit": kte.unit, "rul_true": yte, "lstm": pt}).to_csv(out / f"lstm_test_predictions_{subset}.csv", index=False)
    pd.DataFrame({"unit": kva.unit, "cycle": kva.cycle, "lstm": pv}).to_csv(out / f"lstm_val_predictions_{subset}.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subsets", nargs="*")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=64)
    a = ap.parse_args()
    cfg = load_config()
    for s in a.subsets or cfg["datasets"]:
        r = run(s, cfg, a.window, a.epochs, hidden=a.hidden)
        print(f"\n=== {s} LSTM (window {r['window']}, best epoch {r['best_epoch']}/{r['epochs_run']}, {r['train_seconds']}s) ===")
        for k in ("val_capped", "test_official", "test_capped"):
            print(f"  {k:14s} " + "  ".join(f"{m}={r[k][m]:.2f}" for m in ("rmse", "mae", "nasa_score", "rmse_rul_le_30")))


if __name__ == "__main__":
    main()
