"""Novelty 2b - two counting Bloom filters with one "essence" key, on a claim stream.

  LEGIT filter  hashes legitimate claims. A claim that matches is filtered off (accepted, no model call).
  FRAUD filter  hashes fraudulent claims. A claim that matches is filtered off (rejected, no model call).
  A claim that does not match passes through the filter and is checked by the ensemble model.

Same methodology for both filters:
  key (essence)  quartile bins of the m features most informative of the label (mutual information on the
                 pre-fill claims only; features correlated |r| >= 0.8 with an already chosen one are skipped).
                 No IDs: claims of similar behaviour share a key.
  match          all k counters of the key >= c (counting-filter threshold)
  protocol       --protocol shuffle (default): the pool (held-out providers' claims from the cutoff on) is shuffled
                 at random; 30 % is the labelled pre-fill, the other 70 % is streamed in random order. The pre-fill
                 then holds claims of the same providers that are streamed (optimistic).
                 --protocol time: no look-ahead. Pre-fill = a random sample of the TRAINING providers' labelled
                 claims before the cutoff (sized 30 : 70 against the stream); stream = ALL held-out providers'
                 claims from the cutoff on, in date order. Streamed providers are never in the pre-fill.
  pre-fill       legitimate claims go into the LEGIT filter, fraudulent claims into the FRAUD filter
  stream         micro-batches of 1,000 claims (Spark Structured Streaming); every streamed claim goes to the filter
  self-update    a claim that passed through and the model calls legitimate is added to the LEGIT filter
                 (model calls it fraudulent -> added to the FRAUD filter)
  false-positive rate
                 LEGIT filter: % of fraudulent claims filtered off;  FRAUD filter: % of legitimate claims filtered off

Model and provider profile: the deployment ensemble of the batch layer (python -m fraud.novelty2_stream).

Run:  python -m fraud.novelty2_essence [--protocol shuffle|time] [--thresholds 1 50 100] [--prefill 0.3] [--batch 1000]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from sklearn.metrics import mutual_info_score

from . import config
from .graph_features import LABEL_AWARE
from .metrics import evaluate
from .novelty2_stream import DEPLOY_PROFILE, TriageEngine, bloom_udf, prepare_stream_source
from .spark_session import get_spark

N_FEATURES, N_BINS, MAX_CORR = 6, 4, 0.8
# IDs and coded categories; label-aware graph features are excluded too, so the key stays label-free (for training
# providers they are out-of-fold estimates, for held-out providers they use all training labels: not comparable)
NOT_ESSENCE = {"Provider", "ClaimID", "label", "ClaimStartDt", "ClaimEndDt", "BeneID", "AttendingPhysician",
               "OperatingPhysician", "OtherPhysician", "ClmAdmitDiagnosisCode", "ClmDiagnosisCode_1",
               "ClmDiagnosisCode_2", "ClmProcedureCode_1", "State", "Race", "mb", "h", "week", *LABEL_AWARE}


def choose_essence(pre: pd.DataFrame):
    """Top features by mutual information with the label, binned into quartiles (edges from pre-fill only)."""
    cand = [c for c in pre.columns if c not in NOT_ESSENCE and pd.api.types.is_numeric_dtype(pre[c])
            and pre[c].nunique() > 1]
    edges = {c: np.unique(np.nanquantile(pre[c].astype(float), np.linspace(0, 1, N_BINS + 1)[1:-1])) for c in cand}
    y = pre["label"].to_numpy()

    def bins(c):
        v = pre[c].astype(float)
        return np.where(v.isna(), -1, np.searchsorted(edges[c], v.fillna(0).to_numpy(), side="right"))
    mi = {c: mutual_info_score(y, bins(c)) for c in cand}
    chosen = []
    for c in sorted(mi, key=mi.get, reverse=True):
        if all(abs(np.nan_to_num(pre[[c, x]].corr().iloc[0, 1])) < MAX_CORR for x in chosen):
            chosen.append(c)
        if len(chosen) == N_FEATURES:
            break
    return chosen, {c: edges[c].tolist() for c in chosen}, {c: round(mi[c], 4) for c in chosen}


def essence_col(feats, edges):
    parts = []
    for c in feats:
        b = sum((F.when(F.col(c) >= float(e), 1).otherwise(0) for e in edges[c]), F.lit(0))
        parts.append(F.when(F.col(c).isNull(), F.lit("n")).otherwise(b.cast("string")))
    return F.concat_ws("|", F.lit("E"), *parts)


def write_microbatches(spark, df, src):
    """One parquet file per micro-batch, mtimes in batch order, so maxFilesPerTrigger=1 replays them in order."""
    tmp = f"{src}_by_mb"
    df.repartition("mb").write.mode("overwrite").partitionBy("mb").parquet(tmp)
    jvm, conf = spark._jvm, spark._jsc.hadoopConfiguration()
    P = jvm.org.apache.hadoop.fs.Path
    fs = P(src).getFileSystem(conf)
    fs.delete(P(src), True)
    fs.mkdirs(P(src))
    mbs = sorted(int(r[0]) for r in df.select("mb").distinct().collect())
    for i in mbs:
        for st in fs.listStatus(P(f"{tmp}/mb={i}")):
            if st.getPath().getName().endswith(".parquet"):
                dst = P(f"{src}/{i:04d}_{st.getPath().getName()}")
                fs.rename(st.getPath(), dst)
                fs.setTimes(dst, 1_600_000_000_000 + i * 1000, -1)
    fs.delete(P(tmp), True)
    return len(mbs)


class EssenceEngine(TriageEngine):
    """kind = 'legit' | 'fraud' | 'none' (model only). Reuses the deployment model/profile of TriageEngine."""

    def __init__(self, spark, kind: str, c: int, capacity: int, fp_rate: float, prefill_keys, tag: str = ""):
        super().__init__(spark, "model_only", capacity, fp_rate)
        self.kind, self.c = kind, c
        self.mode = "model_only" if kind == "none" else f"{kind}_filter_c{c}"
        self.out_path = f"{config.STREAM_DIR}/essence{tag}/{self.mode}"
        for key in prefill_keys:
            self.bloom.add(key)
        self.n_prefill, self.n_updates = len(prefill_keys), 0

    def process(self, batch, batch_id: int):
        t0 = time.time()
        if self.kind == "none":
            df = batch.withColumn("match", F.lit(False))
        else:
            df = batch.withColumn("match", bloom_udf(self.bloom.bits(self.c), self.bloom.m, self.bloom.k)(F.array("sig")))
        df = df.cache()
        df.count()
        t1 = time.time()
        ids = ["ClaimID", "Provider", "label", "sig"]
        off = df.filter("match").select(*ids, F.lit(None).cast("double").alias("p_fraud"),
                                        F.lit("ACCEPT_FILTER" if self.kind == "legit" else "REJECT_FILTER").alias("decision"))
        scored = self.score(df.filter(~F.col("match")), ids).cache()  # passed through -> ensemble
        scored.count()
        t2 = time.time()
        out = off.unionByName(scored).withColumn("batch_id", F.lit(batch_id)).cache()
        out.write.mode("append").parquet(self.out_path)
        if self.kind != "none":  # self-update with the model's verdict on the claims that passed through
            verdict = "ACCEPT" if self.kind == "legit" else "REJECT_MODEL"
            for r in scored.filter(F.col("decision") == verdict).select("sig").collect():
                self.bloom.add(r["sig"])
                self.n_updates += 1
        n = out.count()
        df.unpersist()
        scored.unpersist()
        out.unpersist()
        self.batch_stats.append({"batch_id": batch_id, "n_claims": n, "batch_secs": time.time() - t0,
                                 "filter_stage_secs": t1 - t0, "model_stage_secs": t2 - t1})


def run(spark, eng: EssenceEngine, src: str, schema):
    p = spark._jvm.org.apache.hadoop.fs.Path(eng.out_path)
    p.getFileSystem(spark._jsc.hadoopConfiguration()).delete(p, True)
    t0 = time.time()
    q = (spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(src)
         .writeStream.foreachBatch(eng.process)
         .option("checkpointLocation", f"{config.CHECKPOINT_DIR}/essence_{eng.mode}_{int(t0 * 1000)}")
         .trigger(availableNow=True).start())
    q.awaitTermination()
    return spark.read.parquet(eng.out_path).toPandas(), time.time() - t0


def summarize(eng: EssenceEngine, dec: pd.DataFrame, wall: float) -> dict:
    y = dec["label"].to_numpy()
    d = dec["decision"]
    off = d.str.endswith("_FILTER").to_numpy()
    m = evaluate(y, d.str.startswith("REJECT").to_numpy().astype(float), 0.5)
    own = (y == 0) if eng.kind == "legit" else (y == 1)
    st = pd.DataFrame(eng.batch_stats)
    row = {"filter": eng.kind, "c": eng.c if eng.kind != "none" else None, "claims": len(dec),
           "legit_claims": int((y == 0).sum()), "fraud_claims": int((y == 1).sum()),
           "filtered_off_pct": 100 * off.mean(), "passed_to_model_pct": 100 * (1 - off.mean())}
    if eng.kind != "none":
        row.update({"false_positive_rate_pct": 100 * off[~own].mean(), "wrong_class_filtered_off": int(off[~own].sum()),
                    "own_class_filtered_off_pct": 100 * off[own].mean()})
    row.update({"system_recall": m["recall"], "system_precision": m["precision"], "system_f1": m["f1"],
                "system_false_alarm_rate": m["type_I_error"], "prefill_hashed": eng.n_prefill,
                "self_update_hashed": eng.n_updates, "wall_secs": wall,
                "filter_stage_secs": st["filter_stage_secs"].sum(), "model_stage_secs": st["model_stage_secs"].sum()})
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["shuffle", "time"], default="shuffle",
                    help="shuffle: pre-fill and stream drawn at random from the held-out claims after the cutoff; "
                         "time: pre-fill from training providers before the cutoff, stream after it in date order")
    ap.add_argument("--thresholds", type=int, nargs="+", default=[1, 50, 100], help="counter threshold c (<= 255)")
    ap.add_argument("--prefill", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=1000, help="claims per micro-batch")
    ap.add_argument("--cutoff", default=config.DEPLOY_CUTOFF)
    ap.add_argument("--capacity", type=int, default=100_000)
    ap.add_argument("--fp-rate", type=float, default=1e-3)
    args = ap.parse_args()
    spark = get_spark("novelty2-essence-filters")
    tag = "" if args.protocol == "shuffle" else f"_{args.protocol}"  # output suffix; shuffle keeps the old names

    # pool = held-out providers' claims from the cutoff on; random order = hash of ClaimID with a fixed seed
    pool = spark.read.parquet(prepare_stream_source(spark, None, args.cutoff))
    if args.protocol == "shuffle":
        order = (pool.select("ClaimID", F.xxhash64("ClaimID", F.lit(config.SEED)).alias("h")).toPandas()
                 .sort_values("h", kind="stable").reset_index(drop=True))
        n_pre = int(args.prefill * len(order))
        order["mb"] = -1
        order.loc[n_pre:, "mb"] = np.arange(len(order) - n_pre) // args.batch
    else:  # time: stream = all held-out claims in date order; pre-fill = training providers' history only
        stream = (pool.select("ClaimID", "ClaimStartDt").toPandas()
                  .sort_values(["ClaimStartDt", "ClaimID"], kind="stable").reset_index(drop=True))
        stream["mb"] = np.arange(len(stream)) // args.batch
        hist = (spark.read.parquet(config.parquet("claims"))
                .where(F.col("ClaimStartDt") < F.lit(args.cutoff).cast("date"))
                .join(spark.read.parquet(config.parquet("stream_providers")), "Provider", "left_anti")
                .select(*pool.columns))
        n_pre = int(round(args.prefill / (1 - args.prefill) * len(stream)))
        pre_ids = (hist.select("ClaimID", F.xxhash64("ClaimID", F.lit(config.SEED)).alias("h")).toPandas()
                   .sort_values("h", kind="stable").head(n_pre).assign(mb=-1))
        order = pd.concat([pre_ids[["ClaimID", "mb"]], stream[["ClaimID", "mb"]]], ignore_index=True)
        pool = pool.unionByName(hist)
    pool = pool.join(spark.createDataFrame(order[["ClaimID", "mb"]]), "ClaimID")
    prof = spark.read.parquet(config.parquet(DEPLOY_PROFILE))
    prof_only = [c for c in prof.columns if c not in pool.columns]
    full = pool.join(prof.select("Provider", *prof_only), "Provider", "left")

    feats, edges, mi = choose_essence(full.where("mb = -1").toPandas())
    keyed = full.withColumn("sig", essence_col(feats, edges)).drop(*prof_only).cache()
    pre = keyed.where("mb = -1").select("label", "sig").toPandas()
    src = f"{config.STREAM_DIR}/essence_source{tag}"
    n_mb = write_microbatches(spark, keyed.where("mb >= 0"), src)
    stream_sig = keyed.where("mb >= 0").groupBy("sig").agg(F.countDistinct("Provider").alias("p")).toPandas()
    pre_keys = set(pre["sig"])
    key_info = {"protocol": args.protocol, "features": feats, "quartile_edges": edges, "mutual_information": mi,
                "prefill_claims": len(pre), "prefill_legit": int((pre.label == 0).sum()),
                "prefill_fraud": int((pre.label == 1).sum()), "stream_claims": int((order["mb"] >= 0).sum()),
                "micro_batches": n_mb, "distinct_keys_in_stream": len(stream_sig),
                "stream_keys_seen_in_prefill": int(stream_sig["sig"].isin(pre_keys).sum()),
                "mean_providers_per_key": round(float(stream_sig["p"].mean()), 1)}
    print(f"[essence] {json.dumps(key_info)}", flush=True)
    (config.RESULTS_DIR / f"novelty2_essence{tag}_key.json").write_text(json.dumps(key_info, indent=2))
    schema = spark.read.parquet(src).schema

    rows = []
    runs = [("none", 0)] + [(k, c) for k in ("legit", "fraud") for c in args.thresholds]
    for kind, c in runs:
        cls = {"legit": 0, "fraud": 1}.get(kind)
        keys = [] if cls is None else pre.loc[pre.label == cls, "sig"].tolist()
        eng = EssenceEngine(spark, kind, c, args.capacity, args.fp_rate, keys, tag)
        dec, wall = run(spark, eng, src, schema)
        rows.append(summarize(eng, dec, wall))
        print(json.dumps(rows[-1]), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / f"novelty2_essence{tag}_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.set_index(["filter", "c"]).T)
    spark.stop()


if __name__ == "__main__":
    main()
