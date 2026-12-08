"""Novelty 1 (part b) - graph-enriched stacking ensemble.

The "ensemble model" of the triage pipeline is trained on link-analysis features. Two evaluations:

provider level (same 5 folds / threshold policy / CPI as Baseline 1), ablation of the feature set:
    tabular                 provider aggregates only
    tabular+graph           + label-free GraphFrames features (PageRank, LPA, triangles, ...)
    tabular+graph+labels    + in-fold guilt-by-association features (fraud-seeded PPR, ...)
  stacking = {CatBoost, XGBoost, LightGBM, RandomForest, MLP} -> Logistic Regression meta-learner.
  Every (variant, fold) cell is a Spark task.

claim level (same provider-grouped 80/20 split as Baseline 2 'grouped'), ablation of what each claim
is told about its provider (Spark-MLlib ClaimEnsemble, same base learners + LR meta as Baseline 2):
    grouped+provider        claim features + the provider's aggregate profile (Baseline 1 features)
    grouped+graph           claim features + provider graph features
    grouped+provider+graph  claim features + both
  Provider-bootstrap 95 % CIs and paired differences are written next to the point estimates.
  The held-out providers are saved; their claims are the stream of the deployment simulation (Novelty 2).

Run:  python -m fraud.novelty1 [--levels provider claim]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer

from . import config
from .baseline1 import NON_FEATURES, load_provider_frame, make_folds, summarize
from .baseline2 import split
from .claim_models import ClaimEnsemble, apply_prep, fit_prep
from .etl import CLAIM_NUMERIC
from .graph_features import LABEL_AWARE, LABEL_FREE, label_aware_table
from .metrics import REPORT_COLS, best_f1_threshold, evaluate
from .models import make_model
from .spark_session import get_spark
from .stats import bootstrap, provider_counts

STACK_BASES = ["CatBoost", "XGBoost", "LightGBM", "RandomForest", "MLP"]


def stacking_task(args):
    """One (variant, fold) cell: OOF base predictions -> LR meta; threshold from meta OOF."""
    variant, fold, Xtr, ytr, Xte, yte, seed = args
    t0 = time.time()
    pre = make_pipeline(SimpleImputer(strategy="median"), PowerTransformer(method="yeo-johnson"))
    Xtr = pre.fit_transform(Xtr)
    Xte = pre.transform(Xte)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = np.zeros((len(ytr), len(STACK_BASES)))
    te_base = np.zeros((len(yte), len(STACK_BASES)))
    for j, name in enumerate(STACK_BASES):
        for tr, va in skf.split(Xtr, ytr):
            oof[va, j] = make_model(name, seed).fit(Xtr[tr], ytr[tr]).predict_proba(Xtr[va])[:, 1]
        te_base[:, j] = make_model(name, seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
    meta_oof = cross_val_predict(meta, oof, ytr, cv=skf, method="predict_proba")[:, 1]
    meta.fit(oof, ytr)
    p = meta.predict_proba(te_base)[:, 1]
    rows = [{"model": "Stacking", **evaluate(yte, p, best_f1_threshold(ytr, meta_oof))}]
    for j, name in enumerate(STACK_BASES):  # base learners on the same features, for the ablation
        rows.append({"model": name, **evaluate(yte, te_base[:, j], best_f1_threshold(ytr, oof[:, j]))})
    secs = time.time() - t0
    for r in rows:
        r.update(variant=variant, fold=fold, fit_secs=secs)
    return rows, dict(zip(STACK_BASES, meta.coef_.ravel().tolist()))


def provider_level(spark):
    pdf = load_provider_frame(spark)
    g = spark.read.parquet(config.parquet("provider_graph_features")).toPandas()
    edges = spark.read.parquet(config.parquet("provider_projection_edges")).toPandas()
    pdf = pdf.merge(g, on="Provider", how="left")
    tab = [c for c in pdf.columns if c not in NON_FEATURES and not c.startswith("g_")]
    y = pdf["label"].to_numpy(dtype=int)
    folds = make_folds(y, pdf["Provider"].to_numpy())
    provs = pdf["Provider"]

    variants = {"tabular": tab, "tabular+graph": tab + LABEL_FREE, "tabular+graph+labels": tab + LABEL_FREE}
    tasks = []
    for k, (tr, te) in enumerate(folds):
        # label-aware features over the full network (incl. unlabelled providers), training-fold labels only
        la = (label_aware_table(g, edges, pdf[["Provider", "label"]], set(provs.iloc[tr]))
              .set_index("Provider").reindex(provs)[LABEL_AWARE].to_numpy())
        la_tr, la_te = la[tr], la[te]
        for v, cols in variants.items():
            Xtr, Xte = pdf.iloc[tr][cols].to_numpy(float), pdf.iloc[te][cols].to_numpy(float)
            if v.endswith("labels"):
                Xtr, Xte = np.c_[Xtr, la_tr], np.c_[Xte, la_te]
            tasks.append((v, k, Xtr, y[tr], Xte, y[te], config.SEED))
    print(f"[novelty1/provider] {len(tasks)} (variant, fold) stacking tasks; "
          f"{len(tab)} tabular + {len(LABEL_FREE)} label-free + {len(LABEL_AWARE)} label-aware graph features")
    t0 = time.time()
    out = spark.sparkContext.parallelize(tasks, len(tasks)).map(stacking_task).collect()
    print(f"[novelty1/provider] done in {time.time() - t0:.0f}s")
    rows = pd.DataFrame([r for rs, _ in out for r in rs])
    rows.to_csv(config.RESULTS_DIR / "novelty1_provider_folds.csv", index=False)
    summ = summarize(rows, ["variant", "model"])
    summ.to_csv(config.RESULTS_DIR / "novelty1_provider_summary.csv")
    meta_w = pd.DataFrame([w for _, w in out]).mean().round(3).to_dict()
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summ.loc[(slice(None), "Stacking"), ["cpi", "f1", "roc_auc", "pr_auc", "precision", "recall", "mcc", "cpi_std"]])
    print(f"mean meta-learner weights: {meta_w}")


CLAIM_VARIANTS = ["grouped+provider", "grouped+graph", "grouped+provider+graph"]


def claim_level(spark):
    """Claim ensemble on the provider-grouped split, one model per feature variant, with provider-bootstrap CIs."""
    t0 = time.time()
    claims = spark.read.parquet(config.parquet("claims"))
    train, test = split(claims, "grouped")
    train_prov = set(train.select("Provider").distinct().toPandas()["Provider"])

    prov = load_provider_frame(spark)  # provider aggregates (label-free, Baseline 1 features)
    tab = [c for c in prov.columns if c not in NON_FEATURES]
    g = spark.read.parquet(config.parquet("provider_graph_features")).toPandas()
    edges = spark.read.parquet(config.parquet("provider_projection_edges")).toPandas()
    la = label_aware_table(g, edges, prov[["Provider", "label"]], train_prov)  # training-provider labels only
    profile = (prov[["Provider"] + tab].merge(g[["Provider"] + LABEL_FREE], on="Provider", how="left")
               .merge(la, on="Provider", how="left"))
    profile_sdf = F.broadcast(spark.createDataFrame(profile).cache())
    keep = ["ClaimID", "Provider", "label", "meta_fold"]
    train = train.join(profile_sdf, "Provider", "left").cache()
    test = test.withColumn("meta_fold", F.lit(-1)).join(profile_sdf, "Provider", "left").cache()
    feature_sets = {"grouped+provider": CLAIM_NUMERIC + tab,
                    "grouped+graph": CLAIM_NUMERIC + LABEL_FREE + LABEL_AWARE,
                    "grouped+provider+graph": CLAIM_NUMERIC + tab + LABEL_FREE + LABEL_AWARE}

    results, preds, meta, tables = [], [], {}, {}
    for variant in CLAIM_VARIANTS:
        feats = feature_sets[variant]
        tv = time.time()
        prep = fit_prep(train, feats)
        train_p = apply_prep(prep, train, keep).cache()
        test_p = apply_prep(prep, test, keep).cache()
        print(f"[novelty1/claim/{variant}] train={train_p.count():,} test={test_p.count():,} claims, {len(feats)} features",
              flush=True)
        ens = ClaimEnsemble(len(feats), seed=config.SEED).fit(train_p, "meta_fold")
        pdf = ens.transform(test_p).select("Provider", "label", *[f"p_{m}" for m in ens.models], "p_Stacking").toPandas()
        y = pdf["label"].to_numpy()
        rows = [{"model": m, **evaluate(y, pdf[f"p_{m}"].to_numpy(), 0.5)} for m in ens.models]
        rows.append({"model": "Stacking(LR meta)@0.5", **evaluate(y, pdf["p_Stacking"].to_numpy(), 0.5)})
        rows.append({"model": "Stacking(LR meta)@tuned", **evaluate(y, pdf["p_Stacking"].to_numpy(), ens.threshold)})
        res = pd.DataFrame(rows)
        res["protocol"] = variant
        results.append(res)
        tables[variant] = provider_counts(pdf["Provider"], y, pdf["p_Stacking"].to_numpy() >= ens.threshold)
        preds.append(pdf[["Provider", "label", "p_Stacking"]].assign(variant=variant, threshold=ens.threshold))
        meta[variant] = {"n_features": len(feats), "threshold": ens.threshold, "fit_secs": ens.fit_secs,
                         "meta_coefficients": dict(zip(ens.models, map(float, ens.meta.coefficients.toArray())))}
        with pd.option_context("display.width", 220, "display.max_columns", 30):
            print(res.set_index("model")[REPORT_COLS].round(4))
        print(f"[novelty1/claim/{variant}] {time.time() - tv:.0f}s", flush=True)
        train_p.unpersist()
        test_p.unpersist()

    res = pd.concat(results, ignore_index=True)
    res.to_csv(config.RESULTS_DIR / "novelty1_claim_summary.csv", index=False)
    pd.concat(preds, ignore_index=True).to_parquet(config.RESULTS_DIR / "novelty1_claim_predictions.parquet", index=False)
    ci, diffs = bootstrap(tables, pairs=[("grouped+provider+graph", "grouped+provider"),
                                         ("grouped+provider+graph", "grouped+graph"),
                                         ("grouped+graph", "grouped+provider")])
    ci.to_csv(config.RESULTS_DIR / "novelty1_claim_ci.csv", index=False)
    diffs.to_csv(config.RESULTS_DIR / "novelty1_claim_ci_diff.csv", index=False)
    print("paired provider-bootstrap differences (stacking, tuned threshold):")
    print(diffs[diffs["metric"].isin(["f1", "precision", "recall", "mcc"])].round(4).to_string(index=False))
    # the held-out providers' claims are the stream of the deployment simulation (Novelty 2)
    test.select("Provider").distinct().write.mode("overwrite").parquet(config.parquet("stream_providers"))
    (config.RESULTS_DIR / "novelty1_claim_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[novelty1/claim] done in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=["provider", "claim"])
    args = ap.parse_args()
    spark = get_spark("novelty1-graph-ensemble")
    if "provider" in args.levels:
        provider_level(spark)
    if "claim" in args.levels:
        claim_level(spark)
    spark.stop()


if __name__ == "__main__":
    main()
