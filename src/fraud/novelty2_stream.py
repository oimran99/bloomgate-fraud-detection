"""Novelty 2 - real-time claim triage: Counting Bloom filter  ->  graph-enriched ensemble  ->  feedback.

Deployment simulation WITHOUT look-ahead, as a lambda architecture:

  batch layer (Spark + GraphFrames on HDFS, run once at the cutoff date T = config.DEPLOY_CUTOFF)
    * claims network from all claims that started before T: labelled training providers, the held-out
      providers' history and the unlabelled Kaggle Test providers
    * provider profile = provider aggregates + label-free graph features + label-aware features
      (training-provider labels only, out-of-fold for training providers), all from claims before T
    * stacking ensemble trained on the training providers' claims before T (saved to HDFS)
  speed layer (Spark Structured Streaming, one micro-batch per calendar week, claims from T on)
    1. Bloom check (executors, broadcast bitmap). Hit -> decided without a model call
    2. Miss -> join the provider profile (broadcast) -> stacking ensemble
         p < threshold -> ACCEPT,  p >= threshold -> REJECT_MODEL
    3. feedback: the filter is updated from the model's decisions (driver keeps the authoritative copy)

The stream replays, in ClaimStartDt order, the claims from T on of the providers held out of training
(the provider-grouped test split of Novelty 1). Nothing dated after T is used to build features or train.

Modes (see MODES):
    model_only      no filter: every claim is scored by the ensemble (reference)
  Deny-list: the key of a claim the model flags is hashed; a later claim with that key is REJECT_BLOOM.
    provider        provider ID -> all later claims of a flagged provider are blocked
    physician_t3    attending physician; a key blocks only after 3 flagged claims (counting-filter threshold)
  Allow-list (the reverse): the key of a claim the model clears with confidence (p < margin x threshold) is
  hashed; a later claim whose key is trusted is ACCEPT_BLOOM, so only doubtful claims reach the ensemble.
  A wrongly trusted key now means a MISSED fraud (false negative), so:
    * a key is trusted only after t confident clean decisions,
    * a shadow sample (--shadow-pct) of trusted claims is still scored; a flag revokes the key for good
      (counting filter: exact deletion), as does any flag on a not-yet-trusted claim with that key.
    allow_provider  provider ID, t=3
The essence-keyed legit / fraud filters (claim-behaviour keys instead of IDs) are in fraud.novelty2_essence.

Run:  python -m fraud.novelty2_stream [--modes model_only provider physician_t3 allow_provider] [--skip-batch-layer]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf

from . import config
from .bloom import CountingBloomFilter, make_bitmap_checker
from .claim_models import ClaimEnsemble, apply_prep, fit_prep
from .etl import CLAIM_NUMERIC, provider_aggregates
from .graph_features import LABEL_AWARE, LABEL_FREE, label_aware_table, label_free_features, network_claims
from .metrics import evaluate
from .spark_session import get_spark
from .stats import bootstrap, provider_counts

DEPLOY_PREP, DEPLOY_ENS, DEPLOY_PROFILE = "deploy_prep", "deploy_ensemble", "deploy_profile"

STREAM_COLS = ["ClaimID", "Provider", "label", "ClaimStartDt", "AttendingPhysician"] + CLAIM_NUMERIC

# mode -> (key columns, counter threshold t for a Bloom hit)
# deny-list: keys hashed on a model flag; allow-list (ALLOW_MODES): keys hashed on a confident clean decision
ALLOW_MODES = {"allow_provider": (["k_provider"], 3)}
MODES = {
    "model_only": ([], 1),
    "provider": (["k_provider"], 1),
    "physician_t3": (["k_att"], 3),
    **ALLOW_MODES,
}


def batch_layer(spark, cutoff: str) -> dict:
    """Everything the deployed system knows at time T: profile + trained ensemble, from claims before T only."""
    t0 = time.time()
    before = F.col("ClaimStartDt") < F.lit(cutoff).cast("date")
    claims = spark.read.parquet(config.parquet("claims"))
    stream_provs = spark.read.parquet(config.parquet("stream_providers"))
    stream = set(stream_provs.toPandas()["Provider"])
    hist = claims.where(before).cache()

    # 1) provider aggregates and 2) claims network, both from history only
    tab = provider_aggregates(hist).drop("label").toPandas()
    tab_cols = [c for c in tab.columns if c != "Provider"]
    g_sdf, edges_sdf = label_free_features(spark, network_claims(spark, before=cutoff))
    g, edges = g_sdf.toPandas(), edges_sdf.toPandas()
    # 3) label-aware features: labels of training providers that already have history at T
    labelled = spark.read.parquet(config.parquet("provider_features")).select("Provider", "label").toPandas()
    known = set(tab["Provider"]) - stream
    la = label_aware_table(g, edges, labelled, known)
    profile = (labelled[["Provider"]].merge(tab, on="Provider", how="left")
               .merge(g[["Provider"] + LABEL_FREE], on="Provider", how="left").merge(la, on="Provider", how="left"))
    spark.createDataFrame(profile).write.mode("overwrite").parquet(config.parquet(DEPLOY_PROFILE))
    psdf = F.broadcast(spark.read.parquet(config.parquet(DEPLOY_PROFILE)))

    # 4) deployment ensemble on the training providers' claims before T
    feats = CLAIM_NUMERIC + tab_cols + LABEL_FREE + LABEL_AWARE
    train = (hist.join(stream_provs, "Provider", "left_anti").join(psdf, "Provider", "left")
             .withColumn("meta_fold", F.abs(F.xxhash64("Provider", F.lit(config.SEED))) % 3))
    prep = fit_prep(train, feats)
    train_p = apply_prep(prep, train, ["ClaimID", "Provider", "label", "meta_fold"]).cache()
    n_train = train_p.count()
    print(f"[batch layer] cutoff {cutoff}: training on {n_train:,} claims of {len(known):,} training providers, "
          f"{len(feats)} features", flush=True)
    ens = ClaimEnsemble(len(feats), seed=config.SEED).fit(train_p, "meta_fold")
    prep.write().overwrite().save(f"{config.MODEL_DIR}/{DEPLOY_PREP}")
    ens.save(spark, f"{config.MODEL_DIR}/{DEPLOY_ENS}")
    train_p.unpersist()
    hist.unpersist()
    info = {"cutoff": cutoff, "train_claims": n_train, "train_providers": len(known), "n_features": len(feats),
            "threshold": ens.threshold, "graph_providers": int(len(g)), "graph_edges": int(len(edges)),
            "cold_start_stream_providers": int(len(stream - set(tab["Provider"]))),
            "stream_providers": len(stream), "fit_secs": ens.fit_secs, "batch_layer_secs": round(time.time() - t0, 1)}
    print(f"[batch layer] {json.dumps(info)}", flush=True)
    (config.RESULTS_DIR / "novelty2_batch_layer.json").write_text(json.dumps(info, indent=2))
    return info


def prepare_stream_source(spark, max_weeks=None, cutoff=None) -> str:
    """Write held-out providers' claims (from the cutoff on) as one parquet file per ISO week (the 'arrival' unit)."""
    src = f"{config.STREAM_DIR}/source"
    claims = spark.read.parquet(config.parquet("claims"))
    if cutoff:
        claims = claims.where(F.col("ClaimStartDt") >= F.lit(cutoff).cast("date"))
    provs = spark.read.parquet(config.parquet("stream_providers"))
    cols = list(dict.fromkeys(STREAM_COLS))
    s = (claims.join(provs, "Provider", "left_semi").select(*cols)
         .withColumn("week", F.date_format(F.date_trunc("week", "ClaimStartDt"), "yyyy-MM-dd")))
    weeks = sorted(r[0] for r in s.select("week").distinct().collect())
    if max_weeks:
        weeks = weeks[:max_weeks]
        s = s.where(F.col("week").isin(weeks))
    (s.repartition("week").sortWithinPartitions("ClaimStartDt")
     .write.mode("overwrite").partitionBy("week").parquet(f"{src}_by_week"))
    # flatten partitions into sequentially named files so maxFilesPerTrigger=1 replays them in order
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    fs = jvm.org.apache.hadoop.fs.Path(src).getFileSystem(conf)
    fs.delete(jvm.org.apache.hadoop.fs.Path(src), True)
    fs.mkdirs(jvm.org.apache.hadoop.fs.Path(src))
    for i, w in enumerate(weeks):
        part_dir = jvm.org.apache.hadoop.fs.Path(f"{src}_by_week/week={w}")
        for st in fs.listStatus(part_dir):
            name = st.getPath().getName()
            if name.endswith(".parquet"):
                dst = jvm.org.apache.hadoop.fs.Path(f"{src}/{i:04d}_{w}_{name}")
                fs.rename(st.getPath(), dst)
                # the file source replays oldest-mtime first: make mtime follow the calendar
                fs.setTimes(dst, 1_600_000_000_000 + i * 1000, -1)
    fs.delete(jvm.org.apache.hadoop.fs.Path(f"{src}_by_week"), True)
    print(f"stream source: {s.count():,} claims from {provs.count():,} held-out providers in {len(weeks)} weekly files")
    return src


def with_keys(df: DataFrame) -> DataFrame:
    """Bloom keys: provider ID, and attending physician (null when the claim has none = no key)."""
    return (df.withColumn("k_provider", F.concat(F.lit("P|"), F.col("Provider")))
            .withColumn("k_att", F.when(F.col("AttendingPhysician").isNotNull(),
                                        F.concat(F.lit("A|"), F.col("AttendingPhysician")))))


def bloom_udf(bits: bytes, m: int, k: int):
    @pandas_udf("boolean")
    def hit(keys: pd.Series) -> pd.Series:  # each row: array of the mode's keys; hit if any key is in the filter
        contains = make_bitmap_checker(bits, m, k)
        return pd.Series([any(contains(x) for x in arr if x is not None) for arr in keys], dtype=bool)
    return hit


class TriageEngine:
    def __init__(self, spark, mode: str, capacity: int, fp_rate: float, shadow_pct: int = 10,
                 allow_margin: float = 0.5):
        self.spark = spark
        self.mode = mode
        self.keys, self.t = MODES[mode]
        self.allow = mode in ALLOW_MODES
        self.shadow_pct = shadow_pct  # allow-list: % of trusted claims still scored (deterministic by ClaimID)
        self.allow_margin = allow_margin  # allow-list: trust only p < margin x threshold
        self.revoked = set()  # allow-list: keys that were flagged once are never trusted again
        self.bloom = CountingBloomFilter(capacity, fp_rate)
        self.inserted = {}  # key -> times added (capped at t), for exact deletion and accounting
        self.prep = PipelineModel.load(f"{config.MODEL_DIR}/{DEPLOY_PREP}")
        self.ens = ClaimEnsemble.load(spark, f"{config.MODEL_DIR}/{DEPLOY_ENS}")
        self.profile = F.broadcast(spark.read.parquet(config.parquet(DEPLOY_PROFILE)).cache())
        self.batch_stats = []
        self.out_path = f"{config.STREAM_DIR}/decisions/{mode}"

    def score(self, df: DataFrame, ids) -> DataFrame:
        scored = self.ens.transform(self.prep.transform(df.join(self.profile, "Provider", "left")).select(*ids, "features"))
        return scored.select(*ids, F.col("p_Stacking").alias("p_fraud"),
                             F.when(F.col("p_Stacking") >= self.ens.threshold, "REJECT_MODEL").otherwise("ACCEPT").alias("decision"))

    def process(self, batch: DataFrame, batch_id: int):
        t0 = time.time()
        df = with_keys(batch)
        if self.keys:
            hit = bloom_udf(self.bloom.bits(self.t), self.bloom.m, self.bloom.k)
            df = df.withColumn("bloom_hit", hit(F.array(*self.keys)))
        else:
            df = df.withColumn("bloom_hit", F.lit(False))
        shadow = (F.abs(F.xxhash64("ClaimID")) % 100) < self.shadow_pct
        df = df.withColumn("to_model", (~F.col("bloom_hit")) | (shadow if self.allow else F.lit(False)))
        df = df.cache()
        df.count()  # materialise the Bloom stage so its cost is timed on its own
        t_bloom = time.time()
        ids = ["ClaimID", "Provider", "label", *self.keys]
        blocked = df.filter(~F.col("to_model")).select(*ids, F.lit(None).cast("double").alias("p_fraud"),
                                                       F.lit("ACCEPT_BLOOM" if self.allow else "REJECT_BLOOM").alias("decision"))
        scored = self.score(df.filter("to_model"), ids).cache()
        scored.count()  # materialise the model stage (feature join + 4 base learners + meta-learner)
        t_model = time.time()
        out = blocked.unionByName(scored).withColumn("batch_id", F.lit(batch_id)).cache()
        out.write.mode("append").parquet(self.out_path)
        counts = {r["decision"]: r["count"] for r in out.groupBy("decision").count().collect()}
        n_model = counts.get("ACCEPT", 0) + counts.get("REJECT_MODEL", 0)

        # feedback: hash flagged claims into the filter (driver keeps the authoritative copy)
        new_keys = revoked = 0
        if self.allow:
            new_keys, revoked = self._allow_feedback(scored)
        elif self.keys:
            # one row per flagged claim: with t > 1 every flag counts towards the key's threshold
            flagged = out.filter("decision = 'REJECT_MODEL'").select(*self.keys).collect()
            for r in flagged:
                for key in (r[c] for c in self.keys):
                    n = self.inserted.get(key, 0) if key is not None else self.t
                    if n >= self.t:
                        continue
                    self.bloom.add(key)
                    self.inserted[key] = n + 1
                    new_keys += n == 0
        df.unpersist()
        scored.unpersist()
        out.unpersist()
        dt = time.time() - t0
        n = sum(counts.values())
        self.batch_stats.append({
            "batch_id": batch_id, "n_claims": n, "bloom_rejects": counts.get("REJECT_BLOOM", 0),
            "bloom_allows": counts.get("ACCEPT_BLOOM", 0), "revoked_keys": revoked,
            "model_scored": n_model, "model_rejects": counts.get("REJECT_MODEL", 0),
            "accepted": counts.get("ACCEPT", 0), "new_bloom_keys": new_keys,
            "bloom_items": self.bloom.n_items, "bloom_fill": self.bloom.fill_ratio(),
            "bloom_expected_fpr": self.bloom.expected_fpr(), "batch_secs": dt,
            "bloom_stage_secs": t_bloom - t0, "model_stage_secs": t_model - t_bloom,
            "feedback_secs": time.time() - t_model, "claims_per_sec": n / dt if dt else 0.0,
        })


    def _allow_feedback(self, scored: DataFrame):
        """Allow-list update from the scored claims (incl. the shadow sample): flags revoke, confident cleans trust."""
        rows = scored.select("decision", "p_fraud", *self.keys).collect()
        flagged = {r[c] for r in rows if r["decision"] == "REJECT_MODEL" for c in self.keys} - {None}
        revoked = 0
        for key in flagged - self.revoked:  # revoke first: one flag outweighs any number of clean decisions
            for _ in range(self.inserted.pop(key, 0)):
                self.bloom.remove(key)
            self.revoked.add(key)
            revoked += 1
        cut = self.allow_margin * self.ens.threshold
        new_keys = 0
        for r in rows:
            if r["decision"] != "ACCEPT" or r["p_fraud"] >= cut:
                continue
            for key in (r[c] for c in self.keys):
                if key is None or key in self.revoked:
                    continue
                n = self.inserted.get(key, 0)
                if n < self.t:
                    self.bloom.add(key)
                    self.inserted[key] = n + 1
                    new_keys += n == 0
        return new_keys, revoked


def run_mode(spark, src: str, mode: str, args, schema):
    eng = TriageEngine(spark, mode, args.capacity, args.fp_rate, args.shadow_pct, args.allow_margin)
    fs_path = spark._jvm.org.apache.hadoop.fs.Path(eng.out_path)
    fs_path.getFileSystem(spark._jsc.hadoopConfiguration()).delete(fs_path, True)
    ckpt = f"{config.CHECKPOINT_DIR}/stream_{mode}_{int(time.time())}"
    t0 = time.time()
    q = (spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(src)
         .writeStream.foreachBatch(eng.process).option("checkpointLocation", ckpt)
         .trigger(availableNow=True).start())
    q.awaitTermination()
    wall = time.time() - t0
    dec = spark.read.parquet(eng.out_path).toPandas()
    stats = pd.DataFrame(eng.batch_stats)
    return eng, dec, stats, wall


def summarize_mode(mode, dec: pd.DataFrame, stats: pd.DataFrame, wall: float, eng: TriageEngine) -> dict:
    y = dec["label"].to_numpy()
    reject = dec["decision"].str.startswith("REJECT").to_numpy().astype(float)
    m = evaluate(y, reject, 0.5)  # decision-level metrics (AUCs are degenerate on hard decisions)
    prov = dec.groupby("Provider").agg(label=("label", "first"), rejected=("decision", lambda s: s.str.startswith("REJECT").any()))
    pm = evaluate(prov["label"].to_numpy(), prov["rejected"].to_numpy().astype(float), 0.5)
    bloom_rej = dec[dec["decision"] == "REJECT_BLOOM"]
    bloom_acc = dec[dec["decision"] == "ACCEPT_BLOOM"]
    n = len(dec)
    return {
        "mode": mode, "claims": n, "batches": len(stats), "wall_secs": round(wall, 1),
        "claims_per_sec": round(n / wall, 1),
        "mean_batch_latency_ms": round(1000 * stats["batch_secs"].mean(), 1),
        "p95_batch_latency_ms": round(1000 * stats["batch_secs"].quantile(0.95), 1),
        "model_calls": int(stats["model_scored"].sum()),
        "model_calls_saved_pct": round(100 * (n - stats["model_scored"].sum()) / n, 2),
        "bloom_stage_secs": round(stats["bloom_stage_secs"].sum(), 1),
        "model_stage_secs": round(stats["model_stage_secs"].sum(), 1),
        "bloom_rejects": int(len(bloom_rej)),
        "bloom_rejects_legit_provider": int((bloom_rej["label"] == 0).sum()),
        "bloom_allows": int(len(bloom_acc)),
        "bloom_allows_fraud_provider": int((bloom_acc["label"] == 1).sum()),
        "revoked_keys": len(eng.revoked),
        "bloom_keys": len(eng.inserted), "bloom_memory_kb": round(eng.bloom.memory_bytes() / 1024, 1),
        "bloom_expected_fpr": eng.bloom.expected_fpr(),
        "claim_precision": round(m["precision"], 4), "claim_recall": round(m["recall"], 4),
        "claim_f1": round(m["f1"], 4), "claim_mcc": round(m["mcc"], 4), "claim_accuracy": round(m["accuracy"], 4),
        "claim_type_I": round(m["type_I_error"], 4), "claim_type_II": round(m["type_II_error"], 4),
        "provider_precision": round(pm["precision"], 4), "provider_recall": round(pm["recall"], 4),
        "provider_f1": round(pm["f1"], 4), "provider_cpi_hard": round(pm["cpi"], 4),
    }


def mode_counts(dec: pd.DataFrame) -> pd.DataFrame:
    """Per-provider counts for the bootstrap: confusion counts + wrongful Bloom blocks + model calls."""
    d = dec["decision"]
    return provider_counts(dec["Provider"], dec["label"], d.str.startswith("REJECT"),
                           extra={"legit_blocked_by_bloom": (d == "REJECT_BLOOM") & (dec["label"] == 0),
                                  "fraud_passed_by_bloom": (d == "ACCEPT_BLOOM") & (dec["label"] == 1),
                                  "model_calls": ~d.isin(["REJECT_BLOOM", "ACCEPT_BLOOM"])})


def scoring_benchmark(spark, src: str, eng: "TriageEngine", sizes=(1_000, 5_000, 20_000), reps=2) -> dict:
    """Where does scoring time go? Fit  secs = fixed overhead + per-claim cost x claims  on the stream claims.
    At this volume the fixed per-batch Spark overhead dominates; at scale the per-claim term does, and the
    Bloom filter's saved model calls scale with it."""
    base = spark.read.parquet(src)
    n_all = base.count()
    pts = []
    for n in [s for s in sizes if s <= n_all] or [n_all]:
        df = base.limit(n).cache()
        df.count()
        best = min(_timed(lambda: eng.score(df, ["ClaimID", "Provider", "label"]).agg(F.sum("p_fraud")).first())
                   for _ in range(reps))
        pts.append((n, best))
        df.unpersist()
    ns, secs = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts])
    slope, icpt = np.polyfit(ns, secs, 1) if len(pts) > 1 else (secs[0] / ns[0], 0.0)
    return {"points": [{"claims": int(n), "secs": round(s, 3)} for n, s in pts],
            "fixed_overhead_secs": round(float(icpt), 3), "per_claim_ms": round(1000 * float(slope), 4)}


def _timed(fn) -> float:
    t = time.time()
    fn()
    return time.time() - t


def bloom_microbenchmark(n_keys=200_000, fp_rate=1e-3) -> dict:
    """Driver-side cost of a Bloom lookup vs. its theoretical/empirical false-positive rate."""
    bf = CountingBloomFilter(n_keys, fp_rate)
    for i in range(n_keys):
        bf.add(f"P|member{i}")
    probes = [f"P|absent{i}" for i in range(50_000)]
    t = time.perf_counter()
    hits = bf.contains_many(probes)
    dt = time.perf_counter() - t
    py_set_bytes = sum(len(f"P|member{i}") + 49 for i in range(n_keys)) + 8 * n_keys * 2
    return {"keys": n_keys, "target_fpr": fp_rate, "empirical_fpr": float(hits.mean()),
            "lookup_us": 1e6 * dt / len(probes), "m_counters": bf.m, "k_hashes": bf.k,
            "memory_kb_counting": bf.memory_bytes() / 1024, "memory_kb_bitmap": bf.m / 8 / 1024,
            "memory_kb_python_set_est": py_set_bytes / 1024}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument("--cutoff", default=config.DEPLOY_CUTOFF, help="deployment date T (no data after T is used)")
    ap.add_argument("--skip-batch-layer", action="store_true", help="reuse the saved deployment model/profile")
    ap.add_argument("--capacity", type=int, default=100_000)
    ap.add_argument("--fp-rate", type=float, default=1e-3)
    ap.add_argument("--shadow-pct", type=int, default=10,
                    help="allow-list: %% of trusted claims still scored, to catch and revoke wrongly trusted keys")
    ap.add_argument("--allow-margin", type=float, default=0.5,
                    help="allow-list: a clean decision builds trust only if p < margin x model threshold")
    ap.add_argument("--max-weeks", type=int, default=6 if config.SMOKE else None,
                    help="replay only the first N weeks (smoke tests)")
    args = ap.parse_args()

    spark = get_spark("novelty2-bloom-stream", graphframes=True)
    if not args.skip_batch_layer:
        batch_layer(spark, args.cutoff)
    src = prepare_stream_source(spark, args.max_weeks, args.cutoff)
    schema = spark.read.parquet(src).schema

    summaries, tables = [], {}
    for mode in args.modes:
        eng, dec, stats, wall = run_mode(spark, src, mode, args, schema)
        stats.to_csv(config.RESULTS_DIR / f"novelty2_batches_{mode}.csv", index=False)
        s = summarize_mode(mode, dec, stats, wall, eng)
        summaries.append(s)
        tables[mode] = mode_counts(dec)
        print(json.dumps(s), flush=True)
    out = pd.DataFrame(summaries)
    out.to_csv(config.RESULTS_DIR / "novelty2_summary.csv", index=False)

    # provider-bootstrap CIs; paired differences vs the model alone and vs the provider-keyed filter
    pairs = [(m, "model_only") for m in tables if m != "model_only" and "model_only" in tables]
    pairs += [(m, "provider") for m in tables
              if m not in ("model_only", "provider") and m not in ALLOW_MODES and "provider" in tables]
    ci, diffs = bootstrap(tables, pairs=pairs)
    ci.to_csv(config.RESULTS_DIR / "novelty2_ci.csv", index=False)
    diffs.to_csv(config.RESULTS_DIR / "novelty2_ci_diff.csv", index=False)

    bench = scoring_benchmark(spark, src, TriageEngine(spark, "model_only", args.capacity, args.fp_rate))
    print(f"scoring benchmark: {json.dumps(bench)}")
    (config.RESULTS_DIR / "novelty2_scoring_benchmark.json").write_text(json.dumps(bench, indent=2))
    mb = bloom_microbenchmark(fp_rate=args.fp_rate)
    (config.RESULTS_DIR / "novelty2_bloom_microbenchmark.json").write_text(json.dumps(mb, indent=2))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.set_index("mode").T)
        print(diffs[diffs["metric"].isin(["f1", "precision", "recall", "mcc", "legit_blocked_by_bloom"])]
              .round(4).to_string(index=False))
    print(json.dumps(mb, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
