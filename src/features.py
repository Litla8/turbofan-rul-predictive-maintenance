"""Leakage-safe feature engineering for C-MAPSS.

Design rules:
1. Everything learned from data (which sensors to drop, operating-condition clusters,
   normalisation statistics) is learned in `fit()` from TRAINING engines only.
2. Every time-series feature for an engine at cycle t uses only that engine's cycles 1..t
   (trailing windows, expanding baselines). Nothing looks ahead in time.

Usage:
    pipe = FeaturePipeline(windows=(5, 10, 20)).fit(train_df)
    X_train = pipe.transform(train_df)
    X_test  = pipe.transform(test_df)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.ingestion import SENSOR_COLS, SETTING_COLS

ID_COLS = ["unit", "cycle"]


def count_operating_conditions(df: pd.DataFrame, min_share: float = 0.01) -> int:
    """Count distinct operating regimes from the (rounded) settings.
    FD001/FD003 -> 1, FD002/FD004 -> 6."""
    r = pd.DataFrame({
        "a": df["setting_1"].round(0) + 0.0,   # +0.0 turns -0.0 into 0.0
        "b": df["setting_2"].round(2) + 0.0,
        "c": df["setting_3"].round(0) + 0.0,
    })
    share = r.value_counts(normalize=True)
    return int((share >= min_share).sum())


def _rolling_slope(y: pd.Series, window: int) -> pd.Series:
    """Least-squares slope of y against cycle index over a trailing window."""
    x = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    mx = x.rolling(window, min_periods=2).mean()
    my = y.rolling(window, min_periods=2).mean()
    mxy = (x * y).rolling(window, min_periods=2).mean()
    mxx = (x * x).rolling(window, min_periods=2).mean()
    var = mxx - mx * mx
    return ((mxy - mx * my) / var.replace(0, np.nan)).fillna(0.0)


@dataclass
class FeaturePipeline:
    windows: tuple[int, ...] = (5, 10, 20)
    baseline_cycles: int = 10          # an engine's own "healthy" reference = mean of its first N cycles
    min_unique_within_condition: int = 10
    random_state: int = 42

    # learned in fit()
    n_conditions_: int = field(default=0, init=False)
    sensors_: list[str] = field(default_factory=list, init=False)
    dropped_: list[str] = field(default_factory=list, init=False)
    settings_mean_: dict = field(default_factory=dict, init=False)
    settings_std_: dict = field(default_factory=dict, init=False)
    centroids_: list = field(default_factory=list, init=False)
    cond_mean_: dict = field(default_factory=dict, init=False)
    cond_std_: dict = field(default_factory=dict, init=False)

    # ---------- fitting (training engines only) ----------
    def fit(self, train: pd.DataFrame) -> "FeaturePipeline":
        self.n_conditions_ = count_operating_conditions(train)
        s = train[SETTING_COLS]
        self.settings_mean_ = s.mean().to_dict()
        self.settings_std_ = s.std().replace(0, 1.0).to_dict()
        if self.n_conditions_ > 1:
            km = KMeans(self.n_conditions_, n_init=10, random_state=self.random_state)
            km.fit(self._scaled_settings(train))
            self.centroids_ = km.cluster_centers_.tolist()
        else:
            self.centroids_ = [[0.0] * len(SETTING_COLS)]

        cond = self.assign_conditions(train)
        grp = train[SENSOR_COLS].groupby(cond)
        uniq = grp.nunique().median()
        within_std = grp.std().median()
        self.dropped_ = [c for c in SENSOR_COLS
                         if uniq[c] < self.min_unique_within_condition or within_std[c] < 1e-8]
        self.sensors_ = [c for c in SENSOR_COLS if c not in self.dropped_]

        means, stds = grp[self.sensors_].mean(), grp[self.sensors_].std().replace(0, 1.0)
        self.cond_mean_ = {int(k): v.to_dict() for k, v in means.iterrows()}
        self.cond_std_ = {int(k): v.to_dict() for k, v in stds.iterrows()}
        return self

    def _scaled_settings(self, df: pd.DataFrame) -> np.ndarray:
        m = pd.Series(self.settings_mean_); sd = pd.Series(self.settings_std_)
        return ((df[SETTING_COLS] - m) / sd).to_numpy()

    def assign_conditions(self, df: pd.DataFrame) -> pd.Series:
        """Nearest learned centroid. Unseen setting combinations still map to the closest regime."""
        if self.n_conditions_ <= 1:
            return pd.Series(0, index=df.index, name="condition")
        X = self._scaled_settings(df)
        C = np.asarray(self.centroids_)
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        return pd.Series(d.argmin(axis=1), index=df.index, name="condition")

    # ---------- transforming (any data, one engine at a time) ----------
    def normalise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardise each sensor within its operating condition, using training statistics."""
        self._check_fitted()
        cond = self.assign_conditions(df)
        mean = pd.DataFrame.from_dict(self.cond_mean_, orient="index").loc[cond.values].set_index(df.index)
        std = pd.DataFrame.from_dict(self.cond_std_, orient="index").loc[cond.values].set_index(df.index)
        out = df[ID_COLS].copy()
        out[self.sensors_] = (df[self.sensors_] - mean[self.sensors_]) / std[self.sensors_]
        out["condition"] = cond.values
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        df = df.sort_values(ID_COLS)
        norm = self.normalise(df)
        parts = [norm[ID_COLS].reset_index(drop=True)]
        feats = []
        for _, g in norm.groupby("unit", sort=False):
            feats.append(self._unit_features(g))
        X = pd.concat(feats, ignore_index=True)
        out = pd.concat(parts + [X], axis=1)
        # carry labels through if present
        for col in ("rul",):
            if col in df.columns:
                out[col] = df[col].to_numpy()
        return out

    def _unit_features(self, g: pd.DataFrame) -> pd.DataFrame:
        f = {"cycle_feat": g["cycle"].to_numpy(dtype=float)}
        for s in self.sensors_:
            y = g[s].reset_index(drop=True)
            f[f"{s}"] = y.to_numpy()
            for w in self.windows:
                f[f"{s}_mean_{w}"] = y.rolling(w, min_periods=1).mean().to_numpy()
                f[f"{s}_std_{w}"] = y.rolling(w, min_periods=2).std().fillna(0.0).to_numpy()
                f[f"{s}_slope_{w}"] = _rolling_slope(y, w).to_numpy()
            # change vs the engine's own early-life baseline (expanding mean of its first N cycles)
            base = y.expanding().mean().where(np.arange(len(y)) < self.baseline_cycles).ffill()
            f[f"{s}_delta_base"] = (y.rolling(self.windows[0], min_periods=1).mean() - base).to_numpy()
            f[f"{s}_lag_diff"] = y.diff(self.windows[0]).fillna(0.0).to_numpy()
        if self.n_conditions_ > 1:
            cond = g["condition"].to_numpy()
            for k in range(self.n_conditions_):
                onehot = (cond == k).astype(float)
                f[f"cond_{k}"] = onehot
                f[f"cond_{k}_share"] = pd.Series(onehot).expanding().mean().to_numpy()
        return pd.DataFrame(f)

    @property
    def feature_names(self) -> list[str]:
        self._check_fitted()
        names = ["cycle_feat"]
        for s in self.sensors_:
            names.append(s)
            for w in self.windows:
                names += [f"{s}_mean_{w}", f"{s}_std_{w}", f"{s}_slope_{w}"]
            names += [f"{s}_delta_base", f"{s}_lag_diff"]
        if self.n_conditions_ > 1:
            for k in range(self.n_conditions_):
                names += [f"cond_{k}", f"cond_{k}_share"]
        return names

    def _check_fitted(self):
        if not self.sensors_:
            raise RuntimeError("FeaturePipeline is not fitted; call fit(train) first")

    # ---------- persistence ----------
    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FeaturePipeline":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(windows=tuple(d["windows"]), baseline_cycles=d["baseline_cycles"],
                  min_unique_within_condition=d["min_unique_within_condition"], random_state=d["random_state"])
        for k, v in d.items():
            if k.endswith("_"):
                setattr(obj, k, v)
        obj.cond_mean_ = {int(k): v for k, v in obj.cond_mean_.items()}
        obj.cond_std_ = {int(k): v for k, v in obj.cond_std_.items()}
        return obj


def add_failure_label(df: pd.DataFrame, window: int, rul_col: str = "rul") -> pd.Series:
    """1 if the engine fails within `window` cycles (uses the UNCAPPED RUL)."""
    return (df[rul_col] <= window).astype(int)


def split_units(units, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Engine-level split: every cycle of an engine goes to the same side."""
    units = np.sort(np.unique(units))
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(units) * val_fraction)))
    val = np.sort(rng.choice(units, n_val, replace=False))
    tr = np.setdiff1d(units, val)
    return tr, val
