"""Baseline 1 - Fourkiotis & Tsadiras (2025), Future Internet 17, 460.

Provider-level aggregates -> stratified GroupKFold(5) by Provider -> per fold:
median impute -> Yeo-Johnson -> Boruta -> DAE embeddings -> [SMOTE-ENN] -> 8 classifiers,
F1-optimal threshold tuned on inner OOF scores, evaluated with the composite CPI.

Run:  python -m fraud.baseline1 [--samplers none smote_enn] [--boruta-iter 100]
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config
from .cv import fold_preprocess_task, model_task
from .metrics import REPORT_COLS
from .models import B1_MODELS
from .spark_session import get_spark

NON_FEATURES = {"Provider", "label"}


def load_provider_frame(spark):
    pdf = spark.read.parquet(config.parquet("provider_features")).toPandas()
    return pdf.sort_values("Provider").reset_index(drop=True)


def make_folds(y, groups, seed=config.SEED, n=config.N_FOLDS):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def summarize(df: pd.DataFrame, keys) -> pd.DataFrame:
    agg = df.groupby(keys)[REPORT_COLS + ["fit_secs"]].mean()
    std = df.groupby(keys)[["cpi", "f1", "roc_auc"]].std().add_suffix("_std")
    return agg.join(std).sort_values("cpi", ascending=False).round(4)


def run(spark, X, y, folds, models, samplers, representation="dae", boruta_kwargs=None, tag="baseline1"):
    sc = spark.sparkContext
    t0 = time.time()
    prep_args = [(k, X, y, tr, te, representation, boruta_kwargs, config.SEED) for k, (tr, te) in enumerate(folds)]
    preps = sorted(sc.parallelize(prep_args, len(prep_args)).map(fold_preprocess_task).collect(), key=lambda d: d["fold"])
    t_prep = time.time() - t0
    for p in preps:
        print(f"  fold {p['fold']}: Boruta kept {len(p['selected'])}/{X.shape[1]} features "
              f"({p['boruta_iters']} iters), latent dim={p['Ztr'].shape[1]}, {p['prep_secs']:.0f}s")

    tasks = []
    for s in samplers:
        for name in models:
            for k, (tr, te) in enumerate(folds):
                tasks.append((name, s, k, preps[k]["Ztr"], y[tr], preps[k]["Zte"], y[te], config.SEED))
    t1 = time.time()
    out = sc.parallelize(tasks, len(tasks)).map(model_task).collect()
    t_models = time.time() - t1
    rows = pd.DataFrame([m for m, _ in out])
    print(f"[{tag}] preprocessing {t_prep:.0f}s, {len(tasks)} model tasks {t_models:.0f}s on {sc.master}")
    return rows, preps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samplers", nargs="+", default=["none", "smote_enn"])
    ap.add_argument("--models", nargs="+", default=B1_MODELS)
    ap.add_argument("--boruta-iter", type=int, default=5 if config.SMOKE else 100)
    ap.add_argument("--boruta-trees", type=int, default=30 if config.SMOKE else 500)
    args = ap.parse_args()

    spark = get_spark("baseline1-fourkiotis")
    pdf = load_provider_frame(spark)
    feats = [c for c in pdf.columns if c not in NON_FEATURES]
    X = pdf[feats].to_numpy(dtype=float)
    y = pdf["label"].to_numpy(dtype=int)
    folds = make_folds(y, pdf["Provider"].to_numpy())
    print(f"Baseline 1: {len(y)} providers, {y.sum()} fraud ({y.mean():.2%}), {len(feats)} aggregated features")

    rows, preps = run(spark, X, y, folds, args.models, args.samplers,
                      boruta_kwargs={"max_iter": args.boruta_iter, "n_estimators": args.boruta_trees})
    rows.to_csv(config.RESULTS_DIR / "baseline1_folds.csv", index=False)
    summary = summarize(rows, ["sampler", "model"])
    summary.to_csv(config.RESULTS_DIR / "baseline1_summary.csv")
    sel = pd.Series([feats[i] for p in preps for i in p["selected"]]).value_counts()
    sel.rename("folds_selected").to_csv(config.RESULTS_DIR / "baseline1_boruta_selection.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[["cpi", "f1", "roc_auc", "precision", "recall", "mcc", "g_mean", "type_I_error", "type_II_error", "fit_secs"]])
    spark.stop()


if __name__ == "__main__":
    main()
