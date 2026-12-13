# BloomGate Fraud Detection

Healthcare provider fraud detection on Spark and Hadoop. A counting Bloom filter gates a live claims stream, cutting
calls to a graph-enriched (PageRank link analysis) ensemble model by 33–49 % while changing about 1 % of decisions.

Built on the Kaggle [Healthcare Provider Fraud Detection](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis)
dataset (558,211 Medicare claims, 5,410 providers). Two published methods are reproduced as baselines
(Fourkiotis & Tsadiras 2025, provider level; Prova, claim level) and extended with two ideas:

1. **Link analysis.** A network of providers, patients and doctors (GraphFrames: PageRank, communities, triangles)
   gives each provider 18 network features, which feed a stacked ensemble.
2. **Bloom filter gate.** In a Spark Structured Streaming pipeline, a counting Bloom filter decides familiar claims
   on its own; only the rest reach the model, and the model's decisions keep the filter up to date.

The project also includes an interactive analytics dashboard for exploring the experimental results.

## Key findings

All tests use providers the model never saw in training.

| | Baseline | This project |
|---|---|---|
| Is this claim fraudulent? (F1) | 0.60 (Prova, rerun on unseen providers) | **0.89** |
| Honest claims wrongly flagged | 64 % (Prova, rerun on unseen providers) | **6 %** |
| Is this provider fraudulent? (CPI) | 0.644 (paper), 0.696 (our rerun) | **0.711** |
| Trained before 1 July 2009, tested after (F1) | – | **0.88** |
| Claims that reach the model in the live stream | 100 % | **51–67 %** |

* **Provider context is what makes claim-level detection work.** A claim alone says little (labels are per
  provider); adding its provider's profile lifts F1 from 0.60 to 0.87, and the network features to 0.89.
* **Network features cut false alarms about threefold** (18 % to 6 % of honest claims flagged).
* **Prova's reported 0.97 AUC comes from the model recognising providers it has already seen** (its random split
  puts the same providers in training and test). On unseen providers it drops to 0.57 and flags most honest claims.
* **The Bloom filter meets its goal.** ID-keyed filters take 33–49 % of claims off the model; behaviour-keyed
  ("essence") filters take 38–43 % at counter threshold c = 100, also for providers they have never seen. Both
  change about 1 % of decisions or fewer. A lower c skips more claims but changes more decisions.
* **On one machine it saves model calls, not time.** Spark's fixed cost per micro-batch (~1.1 s) outweighs the
  model's work (~0.1 s per 2,000 claims). With real volumes and realistic fraud rates (a few percent), the
  allow-list filter should give an estimated 2.8–5× speed-up; this was not measured.

Full tables with 95 % confidence intervals: [`results/RESULTS.md`](results/RESULTS.md).

## How to run

Runs on Linux or WSL2 (Ubuntu). No sudo needed. A full run takes about 2 hours on one workstation; an NVIDIA GPU
is used automatically if one is found.

**1. Get the data.** Download the [Kaggle dataset](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis)
and unzip it into `data/raw/`.

**2. Set up once.** Downloads JDK 17 and Hadoop 3.4.1 and creates a Python 3.12 environment (PySpark 4.0.1,
GraphFrames 0.10):

```bash
bash scripts/setup_env.sh
```

**3. Run.** Starts HDFS, loads the CSVs into it, runs every stage and writes `results/RESULTS.md`:

```bash
bash scripts/smoke_test.sh       # optional: a few-minute check on a small sample
bash scripts/run_all.sh          # full run; one log per stage in logs/
```

To run selected stages only: `bash scripts/run_all.sh graph_features novelty1 novelty2_stream`.
Stages, in order: `etl`, `baseline1`, `baseline2`, `graph_features`, `novelty1`, `novelty2_stream`,
`novelty2_essence`, `novelty2_essence_time`.

**Options.**
* No HDFS: `export FRAUD_DATA_ROOT=file:///some/dir`.
* A real cluster: `export SPARK_MASTER=spark://host:7077` (or `yarn`) and `SPARK_DRIVER_MEMORY`.
* Native Windows is not supported; use WSL2.

## Interactive healthcare fraud analytics dashboard

The Gradio dashboard reads structured experimental tables directly from `results/RESULTS.md`
and provides interactive Plotly visualizations for:

* Machine learning model performance comparison.
* SHAP feature importance (explainable AI).
* Graph feature ablation analysis.
* Bloom filter efficiency and system performance.

To run only the dashboard, install its dependencies in a Python environment:

```bash
pip install "pandas>=2.2,<3" gradio plotly==6.3.0
python src/fraud/app.py
```

Run these commands from the repository root. Open the URL printed by Gradio. The dashboard
uses existing experimental results; it does not require downloading the dataset, starting HDFS
or retraining the models. Static visualizations are available in `results/charts_png/`.

## Project layout

```
scripts/        setup, HDFS start/stop/ingest, run_all.sh, smoke_test.sh
conf/hadoop/    single-machine HDFS configuration
src/fraud/
  etl.py              CSV -> Parquet, claim features, provider summaries (Spark SQL)
  baseline1.py        Fourkiotis & Tsadiras reproduction (provider level)
  baseline2.py        Prova reproduction (claim level)
  graph_features.py   link analysis with GraphFrames
  novelty1.py         graph-enriched stacked ensemble
  bloom.py            counting Bloom filter
  novelty2_stream.py  streaming pipeline with ID-keyed filters
  novelty2_essence.py behaviour-keyed (essence) legit and fraud filters
  report.py           builds results/RESULTS.md
  analytics.py        extracts experimental tables into Pandas DataFrames
  app.py              interactive fraud analytics dashboard
results/
  RESULTS.md          experimental results
  charts_png/         static experimental visualizations
```

## License

MIT, see [LICENSE](LICENSE).
