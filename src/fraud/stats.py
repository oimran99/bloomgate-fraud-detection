"""Provider-level (cluster) bootstrap: 95 % confidence intervals and paired differences.

Claims of one provider are not independent (labels are per provider), so we resample *providers* with
replacement and recompute every metric from the summed confusion counts. Paired differences use the same
resample for both systems, so a difference is significant when its interval excludes 0.
"""
import numpy as np
import pandas as pd

METRICS = ["precision", "recall", "f1", "mcc", "accuracy", "false_alarm_rate"]


def provider_counts(providers, y, pred, extra: dict | None = None) -> pd.DataFrame:
    """Per-provider confusion counts (+ optional extra per-claim 0/1 columns summed per provider)."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    df = pd.DataFrame({"Provider": np.asarray(providers), "tp": (y == 1) & (pred == 1), "fp": (y == 0) & (pred == 1),
                       "tn": (y == 0) & (pred == 0), "fn": (y == 1) & (pred == 0)})
    for k, v in (extra or {}).items():
        df[k] = np.asarray(v)
    return df.groupby("Provider").sum().astype(float)


def _metrics(S: np.ndarray, cols: list) -> dict:
    c = {k: S[:, i] for i, k in enumerate(cols)}
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn),
            "mcc": (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
            "accuracy": (tp + tn) / (tp + fp + tn + fn),
            "false_alarm_rate": fp / (fp + tn),
        }
    for k in cols:
        if k not in ("tp", "fp", "tn", "fn"):
            out[k] = c[k]  # totals (e.g. legit claims blocked, model calls)
    return out


def bootstrap(tables: dict, pairs=(), n_boot: int = 2000, seed: int = 42):
    """tables: name -> provider_counts(...). Returns (ci, diffs) DataFrames."""
    provs = sorted(set().union(*[set(t.index) for t in tables.values()]))
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(provs), np.full(len(provs), 1.0 / len(provs)), size=n_boot).astype(float)
    point, boots = {}, {}
    for name, t in tables.items():
        C = t.reindex(provs).fillna(0.0)
        cols = list(C.columns)
        point[name] = {k: float(v[0]) for k, v in _metrics(C.to_numpy().sum(0, keepdims=True), cols).items()}
        boots[name] = _metrics(W @ C.to_numpy(), cols)
    ci = pd.DataFrame([{"system": n, "metric": m, "value": point[n][m],
                        "ci_low": np.nanpercentile(b, 2.5), "ci_high": np.nanpercentile(b, 97.5)}
                       for n, bm in boots.items() for m, b in bm.items()])
    rows = []
    for a, b in pairs:
        for m in boots[a]:
            if m not in boots[b]:
                continue
            d = boots[a][m] - boots[b][m]
            lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
            rows.append({"system": a, "vs": b, "metric": m, "diff": point[a][m] - point[b][m],
                         "ci_low": lo, "ci_high": hi, "significant": bool(lo > 0 or hi < 0)})
    return ci, pd.DataFrame(rows)
