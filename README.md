# BloomGate Fraud Detection

Healthcare provider fraud detection on Spark and Hadoop. A counting Bloom filter gates a live claims stream, cutting
calls to a graph-enriched (PageRank link analysis) ensemble model by 33–49 % while changing about 1 % of decisions.

Reproduction of two baselines and two novel big-data extensions on the Kaggle
*Healthcare Provider Fraud Detection* dataset (558,211 claims, 5,410 providers, 9.35 % fraud). The unlabelled
Kaggle Test split (135,392 claims, 1,353 providers) is used only as extra network context for the graph.

| Stage | What | Tech | Module |
|---|---|---|---|
| 0 | Raw CSV on HDFS → schema-enforced parquet; multi-table join; 13 engineered claim features; provider aggregation | HDFS, Spark SQL | `fraud.etl` |
| B1 | **Fourkiotis & Tsadiras (2025)** — provider level, stratified GroupKFold(5), Yeo-Johnson → Boruta → DAE → [SMOTE-ENN] → 8 classifiers, per-fold F1 threshold, CPI | Spark (distributed CV task grid), scikit-learn / XGBoost / LightGBM / CatBoost | `fraud.baseline1` |
| B2 | **Prova** — flat claim-level table, RF / XGBoost / SVM / Isolation Forest / Deep Learning + Stacking (LR meta), SHAP | Spark MLlib, XGBoost-on-Spark, distributed TreeSHAP (`mapInPandas`) | `fraud.baseline2` |
| N1 | **Link analysis** — tripartite Provider–Beneficiary–Physician graph + provider projection; PageRank, connected components, LPA communities, triangles/clustering, sharing ratios; in-fold fraud-seeded personalised PageRank & guilt-by-association → **graph-enriched stacking ensemble** | GraphFrames, Spark | `fraud.graph_features`, `fraud.novelty1` |
| N2 | **Real-time triage** — claim → Counting Bloom filter → (miss) graph-enriched ensemble → (fraud) hash into Bloom filter; deployment simulation without look-ahead (batch layer at a cutoff date, stream after it) | Lambda architecture: Spark/GraphFrames batch layer on HDFS + Spark Structured Streaming, broadcast Bloom bitmap, MLlib | `fraud.novelty2_stream` |

## Triage flow (Novelty 2)

```
claim ──► Bloom filter ──match──► decided without a model call (deny-list: REJECT, allow-list: ACCEPT)
              │no match
              ▼
     enrich with provider graph profile ──► stacking ensemble ──► ACCEPT / REJECT_MODEL
                                                     │
                                                     ▼
                                the decision updates the Bloom filter (self-update)
```
Five filters are compared, each against the model alone (`model_only`):

| Filter | List | Key | Module |
|---|---|---|---|
| `provider` | deny | provider ID; blocks after 1 flag | `fraud.novelty2_stream` |
| `physician_t3` | deny | attending physician; blocks after 3 flags (counting-filter threshold) | `fraud.novelty2_stream` |
| `allow_provider` | allow | provider ID; trusted after 3 confident clean decisions, 10 % spot check, revoked on any flag | `fraud.novelty2_stream` |
| legit filter | allow | essence key (quartile bins of the 6 most informative features); match if counters ≥ c | `fraud.novelty2_essence` |
| fraud filter | deny | same essence key | `fraud.novelty2_essence` |

The essence filters run under two protocols: `--protocol shuffle` (random order, pre-fill from the same providers;
optimistic) and `--protocol time` (pre-fill from training providers before the cutoff, unseen providers streamed
after it).

The stream is a deployment simulation: at the cutoff date (`FRAUD_DEPLOY_CUTOFF`, default 2009-07-01) the batch
layer builds the graph, provider profiles and ensemble from claims before that date only; the held-out providers'
claims after it are streamed week by week.

## Status

Full runs are done (WSL2, RTX 3070). Results: `results/RESULTS.md` (auto-generated tables with provider-bootstrap
95 % confidence intervals). Logs, the detailed metric files and the written reports are produced locally and are not
part of the repository; `bash scripts/run_all.sh` rebuilds them.

Order matters: `etl` → `baseline1`/`baseline2` → `graph_features` → `novelty1` (it saves the held-out providers
that `novelty2_stream` streams) → `novelty2_stream` (batch layer + stream) → `report`.

## Running on Windows — use WSL2 (the GPU workstation)

Run inside **WSL2 Ubuntu** with the Linux scripts (HDFS, GPU incl. Spark XGBoost). The runtime lives in
`~/.local/share/healthcare-fraud-bda`; the code stays in the Windows folder.

```bash
cd "/mnt/c/Users/GG Store/Documents/Projects/healthcare-fraud-bda"
bash scripts/setup_env.sh          # JDK + Hadoop + venv (once)
bash scripts/smoke_test.sh         # minutes; logs/smoke/<stage>.log
bash scripts/run_all.sh            # full run; logs/<stage>.log
```
Native Windows (without WSL2) is not supported: Spark on Windows needs extra workarounds and loses the GPU
path for Spark XGBoost.

## Porting (other GPU machine or Colab)

* `export FRAUD_USE_GPU=1` puts the claim-level XGBoost-on-Spark on CUDA (1 worker per GPU).
  `FRAUD_USE_GPU_PROVIDER=1` does the same for the provider-level XGBoost/CatBoost/LightGBM. Those train on
  ~4k rows, where the GPU rarely helps, so leave it off unless you measure a gain. LightGBM's GPU build may need a CUDA-enabled wheel.
* Run `bash scripts/smoke_test.sh` first on the new machine (minutes), then `bash scripts/run_all.sh`.
* **No HDFS?** `export FRAUD_DATA_ROOT=file:///content/fraud` (or any dir). Raw CSVs are then
  read directly from `FRAUD_RAW_CSV_DIR`.
* **Colab:** Java 17 is needed (`apt-get install -y openjdk-17-jdk-headless`, then set `JAVA_HOME`),
  `pip install -r requirements.txt`, `export PYTHONPATH=$PWD/src`, set the two env vars above, then
  `python -m fraud.etl` etc. GraphFrames' jar is pulled from Maven Central at runtime.
* Spark resources come from `env.sh` (cores − 2, half the RAM). Override them with `SPARK_MASTER` / `SPARK_DRIVER_MEMORY`.
* Full Baseline 1 with paper settings (Boruta 500 trees × 100 iterations, 80 model cells) is CPU-heavy;
  `--boruta-iter 20 --boruta-trees 200` is a quick approximation.

## Design notes / suggestions on the triage plan

1. **What to hash.** Hashing the *whole* record never matches, because every claim has a unique
   ClaimID. So the filters key on entities (provider, attending physician) or on the claim's
   behaviour (the essence key: binned values of the most informative features).
2. **"Discard" on a Bloom hit is risky.** Bloom filters return false positives, and every model
   false positive is written back into the filter. Without a way out, one bad call blacklists a
   legitimate provider for good. Use the *Counting* Bloom filter (supports delete, and a count
   threshold before a key takes effect) and route hits to **pend/review** rather than silent discard.
3. **Labels are provider-level only.** There is no claim-level ground truth: a claim counts as
   "fraud" because its provider is. Report provider-level metrics alongside claim-level ones (the
   stream summary does both).
4. **Leakage.** Label-aware graph features (fraud-seeded PageRank, neighbour fraud rate) are
   computed strictly in-fold, from training labels only. Prova's random claim split is reported only
   for replication; the grouped split is the honest comparison. The streaming test has no look-ahead:
   nothing dated after the cutoff is used to build features or train.

## Setup (no sudo needed)

Download the Kaggle dataset (*Healthcare Provider Fraud Detection Analysis*) and unzip it into `data/raw/`; the data
are not part of the repository.

```bash
bash scripts/setup_env.sh        # JDK 17, Hadoop 3.4.1, Python 3.12 venv (PySpark 4.0.1, GraphFrames 0.10)
source scripts/env.sh
bash scripts/hdfs_start.sh       # pseudo-distributed HDFS on hdfs://localhost:9000 (UI :9870)
bash scripts/hdfs_ingest.sh      # raw CSVs -> hdfs:///fraud/raw
```

## Run

```bash
bash scripts/run_all.sh          # everything, then results/RESULTS.md
bash scripts/run_all.sh graph_features novelty1 novelty2_stream   # selected stages only
# or stage by stage
python -m fraud.etl
python -m fraud.baseline1        # --samplers none smote_enn --boruta-iter 100
python -m fraud.baseline2        # --protocols random grouped
python -m fraud.graph_features
python -m fraud.novelty1         # --levels provider claim
python -m fraud.novelty2_stream  # --cutoff 2009-07-01 --modes model_only provider physician_t3 allow_provider [--skip-batch-layer]
python -m fraud.novelty2_essence # --protocol shuffle|time --thresholds 1 50 100
python -m fraud.report
```

Set `FRAUD_DATA_ROOT=file:///some/dir` to run without HDFS, and `SPARK_MASTER=spark://host:7077`
(or `yarn`) plus `SPARK_DRIVER_MEMORY` to run on a real cluster — the `fraud` package is shipped to
executors automatically when the master is not local.

## Layout

```
conf/hadoop/          core-site.xml, hdfs-site.xml (pseudo-distributed)
scripts/              setup_env.sh, env.sh, hdfs_start/stop/ingest.sh, run_all.sh, smoke_test.sh
src/fraud/
  etl.py              Spark SQL ETL + 13 engineered features + provider aggregation
  preprocess.py       Yeo-Johnson, Boruta, Denoising Autoencoder (fold-local)
  models.py           8 classifiers with the paper's tuned hyper-parameters
  cv.py               Spark-distributed CV task functions
  baseline1.py        Fourkiotis & Tsadiras reproduction
  claim_models.py     MLlib base learners, RFF-SVM, stacking, Isolation Forest, distributed SHAP
  baseline2.py        Prova reproduction (random + grouped protocols)
  graph_features.py   GraphFrames link analysis + in-fold label-aware graph features
  novelty1.py         graph-enriched stacking (provider-level and claim-level ablations)
  bloom.py            Counting Bloom filter
  novelty2_stream.py  batch layer at the cutoff + Structured-Streaming triage engine + benchmarks
  novelty2_essence.py essence-keyed legit/fraud Bloom filters (shuffled or time-ordered stream)
  stats.py            provider-level bootstrap confidence intervals and paired differences
  metrics.py          CPI, MCC, G-mean, Type I/II, threshold tuning
  report.py           results/RESULTS.md
results/              all metrics (CSV/JSON) + RESULTS.md (only RESULTS.md is committed)
```

## Deviations from the papers (deliberate, documented)

* **B1 – Spark's role.** After aggregation the data are 5,410 rows; distributing *one* model over them
  is pointless, so Spark distributes the *experiment grid* (per-fold Boruta/DAE, then
  model × fold × sampler cells) as independent tasks. The 13 engineered features are not listed in
  the paper; ours are in `etl.ENGINEERED`. The DAE is a scikit-learn MLP auto-encoder (latent 16).
* **B2 – scale.** The paper sub-sampled because of Colab limits; we train on all 558k claims. RBF-SVC
  is O(n²) and infeasible at that size, so it is approximated by random Fourier features (D=256) +
  MLlib LinearSVC. Hyper-parameters are fixed sensible values (the paper's grid isn't published).
* **B2 – protocol.** The paper's random claim split puts claims of the same provider in train and
  test while the label is a *provider* label, so it leaks. We report it for replication **and** a
  provider-grouped split, which is the honest number.
