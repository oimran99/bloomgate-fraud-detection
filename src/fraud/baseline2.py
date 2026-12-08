"""Baseline 2 - Prova, "Healthcare Fraud Detection Using Machine Learning" (Pace University).

Flat claim-level schema (inpatient U outpatient + beneficiary + provider label = 558,211 rows),
individual models (RF, XGBoost, SVM, Isolation Forest, Deep Learning) and a Stacking Ensemble with
a Logistic Regression meta-learner, plus SHAP global feature importance.

Everything runs on the *full* dataset in Spark (the original used samples because of Colab limits).

Two evaluation protocols are produced:
  random  : random 80/20 claim split - what the paper did (claims of one provider land on both sides,
            so the provider label leaks; kept for faithful replication)
  grouped : 80/20 split by *provider* (stratified) - leakage-safe, comparable with Baseline 1

Run:  python -m fraud.baseline2 [--protocols random grouped]
"""
import argparse
import json
import time

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from . import config
from .claim_models import (
    BASE_MODELS, ClaimEnsemble, apply_prep, distributed_shap, fit_prep, isolation_forest_scores,
)
from .etl import CLAIM_NUMERIC
from .metrics import REPORT_COLS, evaluate
from .spark_session import get_spark

META_FOLDS = 3


def split(claims: DataFrame, protocol: str, seed=config.SEED, train_frac=0.8):
    if protocol == "random":
        train, test = claims.randomSplit([train_frac, 1 - train_frac], seed)
        train = train.withColumn("meta_fold", (F.rand(seed) * META_FOLDS).cast("int"))
    elif protocol == "grouped":
        provs = claims.select("Provider", "label").distinct()
        tr_p = provs.sampleBy("label", {0: train_frac, 1: train_frac}, seed).select("Provider")
        train = claims.join(tr_p, "Provider", "left_semi")
        test = claims.join(tr_p, "Provider", "left_anti")
        train = train.withColumn("meta_fold", F.abs(F.xxhash64("Provider", F.lit(seed))) % META_FOLDS)
    else:
        raise ValueError(protocol)
    return train, test


def evaluate_predictions(pdf: pd.DataFrame, ens: ClaimEnsemble, iso_thr: float, models) -> pd.DataFrame:
    rows = []
    y = pdf["label"].to_numpy()
    for m in models:
        rows.append({"model": m, **evaluate(y, pdf[f"p_{m}"].to_numpy(), 0.5)})
    rows.append({"model": "IsolationForest", **evaluate(y, pdf["p_IsolationForest"].to_numpy(), iso_thr)})
    rows.append({"model": "Stacking(LR meta)@0.5", **evaluate(y, pdf["p_Stacking"].to_numpy(), 0.5)})
    rows.append({"model": "Stacking(LR meta)@tuned", **evaluate(y, pdf["p_Stacking"].to_numpy(), ens.threshold)})
    return pd.DataFrame(rows)


def run_protocol(spark, claims, feats, protocol, tag, shap=True):
    t0 = time.time()
    train, test = split(claims, protocol)
    prep = fit_prep(train, feats)
    keep = ["ClaimID", "Provider", "label", "meta_fold"]
    train_p = apply_prep(prep, train, keep).cache()
    test_p = apply_prep(prep, test.withColumn("meta_fold", F.lit(-1)), keep).cache()
    n_tr, n_te = train_p.count(), test_p.count()
    print(f"[{tag}/{protocol}] train={n_tr:,} test={n_te:,} claims, {len(feats)} features")

    ens = ClaimEnsemble(len(feats), seed=config.SEED, n_meta_folds=META_FOLDS).fit(train_p, "meta_fold")
    t_fit = time.time() - t0
    pred = ens.transform(test_p)
    pred, iso_thr = isolation_forest_scores(spark, train_p, pred)
    t1 = time.time()
    pdf = pred.select("label", *[f"p_{m}" for m in ens.models], "p_Stacking", "p_IsolationForest").toPandas()
    t_score = time.time() - t1
    res = evaluate_predictions(pdf, ens, iso_thr, ens.models)
    res["protocol"] = protocol
    res["fit_secs"] = res["model"].map(ens.fit_secs)
    meta_coef = dict(zip(ens.models, map(float, ens.meta.coefficients.toArray())))
    print(f"[{tag}/{protocol}] fit {t_fit:.0f}s, scoring {n_te:,} claims {t_score:.1f}s "
          f"({n_te / max(t_score, 1e-9):,.0f} claims/s); meta-learner weights {meta_coef}")

    shap_df = None
    if shap:
        shap_df = distributed_shap(spark, ens.fitted["XGBoost"], test_p, feats)
    train_p.unpersist()
    test_p.unpersist()
    return res, shap_df, {"protocol": protocol, "fit_secs": t_fit, "score_secs": t_score, "n_test": n_te,
                          "meta_coefficients": meta_coef, "stack_threshold": ens.threshold}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="+", default=["random", "grouped"])
    args = ap.parse_args()
    spark = get_spark("baseline2-prova")
    claims = spark.read.parquet(config.parquet("claims"))
    feats = CLAIM_NUMERIC
    all_res, runs = [], []
    for protocol in args.protocols:
        res, shap_df, info = run_protocol(spark, claims, feats, protocol, "baseline2")
        all_res.append(res)
        runs.append(info)
        shap_df.to_csv(config.RESULTS_DIR / f"baseline2_shap_{protocol}.csv", index=False)
        print(f"top-10 SHAP ({protocol}):\n{shap_df.head(10).to_string(index=False)}")
    out = pd.concat(all_res)
    out.to_csv(config.RESULTS_DIR / "baseline2_summary.csv", index=False)
    (config.RESULTS_DIR / "baseline2_runs.json").write_text(json.dumps(runs, indent=2))
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(out.set_index(["protocol", "model"])[REPORT_COLS].round(4))
    spark.stop()


if __name__ == "__main__":
    main()
