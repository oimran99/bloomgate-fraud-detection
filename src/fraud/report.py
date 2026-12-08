"""Collects every results/*.csv|json into one benchmark matrix: results/RESULTS.md

Run:  python -m fraud.report
"""
import pandas as pd

from . import config

R = config.RESULTS_DIR

# Published numbers, for side-by-side comparison.
PAPER_B1 = {  # Fourkiotis & Tsadiras (2025), Table 7 (no resampling) and Table 8 (SMOTE-ENN): CPI, F1, ROC-AUC, P, R
    "none": {"MLP": (.644, .607, .930, .587, .634), "LogisticRegression": (.641, .605, .931, .594, .622),
             "CatBoost": (.639, .608, .933, .642, .581), "RandomForest": (.632, .598, .930, .606, .594),
             "XGBoost": (.629, .597, .930, .621, .579), "SVM_RBF": (.624, .581, .929, .546, .628),
             "LightGBM": (.619, .587, .926, .615, .563), "KNN": (.591, .396, .899, .253, .911)},
    "smote_enn": {"CatBoost": (.633, .603, .932, .651, .563), "SVM_RBF": (.633, .591, .929, .561, .634),
                  "XGBoost": (.631, .599, .929, .615, .587), "MLP": (.631, .588, .933, .563, .629),
                  "LogisticRegression": (.631, .592, .932, .569, .623), "RandomForest": (.621, .582, .929, .582, .595),
                  "LightGBM": (.612, .576, .923, .625, .546), "KNN": (.592, .393, .900, .251, .915)},
}
PAPER_B2 = {  # Prova, Fig. 3: accuracy, precision, recall, F1, ROC-AUC
    "RandomForest": (.9241, .9563, .8383, .8934, .9074), "XGBoost": (.9174, .9734, .8043, .8808, .9622),
    "SVM_RBF": (.8177, .8157, .6713, .7365, .8760), "IsolationForest": (.6255, .5153, .2193, .3076, .4059),
    "DeepLearning_MLP": (.9174, .9481, .6508, .7718, .9094), "Stacking(LR meta)@0.5": (.9280, .9363, .8694, .9016, .9699),
}


def md(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    df = df.copy()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, float):
                cells.append(floatfmt.format(v) if pd.notna(v) else "–")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


COUNT_METRICS = {"legit_blocked_by_bloom", "fraud_passed_by_bloom", "model_calls"}


def _cell(v, lo, hi, count=False):
    if count:
        return f"{v:,.0f} [{lo:,.0f}, {hi:,.0f}]"
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def ci_tables(prefix: str, metrics) -> list:
    """Point estimate [95 % provider-bootstrap CI] per system, and paired differences."""
    out = []
    p, pd_ = R / f"{prefix}_ci.csv", R / f"{prefix}_ci_diff.csv"
    if p.exists():
        d = pd.read_csv(p)
        d = d[d["metric"].isin(metrics)].copy()
        d["cell"] = [_cell(v, lo, hi, m in COUNT_METRICS) for v, lo, hi, m in zip(d["value"], d["ci_low"], d["ci_high"], d["metric"])]
        t = d.pivot(index="system", columns="metric", values="cell").reindex(columns=[m for m in metrics if m in set(d["metric"])])
        out += ["95 % confidence intervals (provider-level bootstrap, 2,000 resamples):\n", md(t.reset_index()), ""]
    if pd_.exists():
        d = pd.read_csv(pd_)
        d = d[d["metric"].isin(metrics)].copy()
        d["difference [95 % CI]"] = [_cell(v, lo, hi, m in COUNT_METRICS) for v, lo, hi, m in zip(d["diff"], d["ci_low"], d["ci_high"], d["metric"])]
        d["significant"] = d["significant"].map({True: "yes", False: "no"})
        out += ["Paired differences (same bootstrap resamples; significant = CI excludes 0):\n",
                md(d[["system", "vs", "metric", "difference [95 % CI]", "significant"]]), ""]
    return out


def section_b1():
    p = R / "baseline1_summary.csv"
    if not p.exists():
        return ""
    s = pd.read_csv(p)
    out = ["## Baseline 1 — Fourkiotis & Tsadiras (provider level, 5-fold GroupKFold, mean over folds)\n"]
    for sampler, title in [("none", "No resampling (paper Table 7)"), ("smote_enn", "SMOTE-ENN in-fold (paper Table 8)")]:
        d = s[s["sampler"] == sampler].copy()
        if d.empty:
            continue
        ref = PAPER_B1[sampler]
        d["paper_CPI"] = d["model"].map(lambda m: ref.get(m, (None,) * 5)[0])
        d["paper_F1"] = d["model"].map(lambda m: ref.get(m, (None,) * 5)[1])
        d["paper_AUC"] = d["model"].map(lambda m: ref.get(m, (None,) * 5)[2])
        cols = ["model", "cpi", "paper_CPI", "f1", "paper_F1", "roc_auc", "paper_AUC", "precision", "recall",
                "mcc", "g_mean", "type_I_error", "type_II_error", "fit_secs"]
        out += [f"### {title}\n", md(d[cols]), ""]
    return "\n".join(out)


def section_b2():
    p = R / "baseline2_summary.csv"
    if not p.exists():
        return ""
    s = pd.read_csv(p)
    out = ["## Baseline 2 — Prova (claim level, full 558,211 claims, Spark MLlib)\n",
           "`random` = random claim split as in the paper (provider identity leaks across the split); "
           "`grouped` = split by provider (leakage-safe).\n"]
    for proto in s["protocol"].unique():
        d = s[s["protocol"] == proto].copy()
        if proto == "random":
            d["paper_acc"] = d["model"].map(lambda m: PAPER_B2.get(m, (None,) * 5)[0])
            d["paper_AUC"] = d["model"].map(lambda m: PAPER_B2.get(m, (None,) * 5)[4])
        cols = ["model", "accuracy"] + (["paper_acc"] if proto == "random" else []) + ["precision", "recall", "f1", "roc_auc"] \
            + (["paper_AUC"] if proto == "random" else []) + ["cpi", "mcc", "fit_secs"]
        out += [f"### protocol = {proto}\n", md(d[cols]), ""]
    for proto in ["random", "grouped"]:
        sp = R / f"baseline2_shap_{proto}.csv"
        if sp.exists():
            out += [f"Top-10 distributed TreeSHAP (XGBoost, {proto}):\n", md(pd.read_csv(sp).head(10), "{:.4f}"), ""]
    return "\n".join(out)


def section_n1():
    out = ["## Novelty 1 — link analysis (GraphFrames) + graph-enriched stacking ensemble\n"]
    g = R / "graph_features_by_class.csv"
    if g.exists():
        out += ["Mean label-free graph feature per class:\n", md(pd.read_csv(g).rename(columns={"Unnamed: 0": "feature"}), "{:.4f}"), ""]
    p = R / "novelty1_provider_summary.csv"
    if p.exists():
        s = pd.read_csv(p)
        d = s[s["model"] == "Stacking"][["variant", "cpi", "cpi_std", "f1", "roc_auc", "pr_auc", "precision", "recall", "mcc", "type_I_error", "type_II_error"]]
        out += ["### Provider level (same folds / CPI as Baseline 1) — stacking ensemble ablation\n", md(d), ""]
        piv = s.pivot_table(index="model", columns="variant", values="cpi").reset_index()
        out += ["CPI of every base learner under each feature set:\n", md(piv), ""]
    c = R / "novelty1_claim_summary.csv"
    b2 = R / "baseline2_summary.csv"
    if c.exists():
        d = pd.read_csv(c)
        if b2.exists():
            b = pd.read_csv(b2)
            d = pd.concat([b[b["protocol"] == "grouped"], d])
        cols = ["protocol", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "cpi", "mcc"]
        out += ["### Claim level (provider-grouped split): claim features vs + provider aggregates vs + graph features\n",
                "`grouped` = Baseline-2 claim features only; `+provider` = + the provider's aggregate profile "
                "(Baseline-1 features); `+graph` = + provider graph features.\n", md(d[cols]), ""]
        out += ci_tables("novelty1_claim", ["f1", "precision", "recall", "mcc", "accuracy", "false_alarm_rate"])
    return "\n".join(out)


def section_n2():
    p = R / "novelty2_summary.csv"
    if not p.exists():
        return ""
    s = pd.read_csv(p)
    out = ["## Novelty 2 — Bloom-filter + ensemble streaming triage (Spark Structured Streaming)\n",
           "Deployment simulation without look-ahead: features, graph and model come only from claims before the "
           "cutoff date; the held-out providers' claims from the cutoff on are streamed week by week.\n"]
    bl = R / "novelty2_batch_layer.json"
    if bl.exists():
        out += ["Batch layer (at the cutoff):\n", "```json", bl.read_text(), "```", ""]
    out += [md(s.set_index("mode").T.reset_index().rename(columns={"index": "metric"}), "{:.4g}"), ""]
    out += ci_tables("novelty2", ["f1", "precision", "recall", "mcc", "false_alarm_rate", "legit_blocked_by_bloom", "fraud_passed_by_bloom", "model_calls"])
    for name, title in [("novelty2_scoring_benchmark.json", "Scoring cost (secs = fixed overhead + per-claim cost x claims)"),
                        ("novelty2_bloom_microbenchmark.json", "Bloom micro-benchmark")]:
        if (R / name).exists():
            out += [f"{title}:\n", "```json", (R / name).read_text(), "```", ""]
    return "\n".join(out)


def section_n2b():
    out = ["## Novelty 2b — essence-keyed legit / fraud Bloom filters\n",
           "False-positive rate: legit filter = % of fraudulent claims filtered off; fraud filter = % of legitimate "
           "claims filtered off.\n"]
    protocols = [("", "Random-shuffle stream (pre-fill = 30 % of the same providers' claims; optimistic)"),
                 ("_time", "Time-based stream, no look-ahead (pre-fill = training providers before the cutoff; "
                           "stream = unseen providers after it, in date order)")]
    for tag, title in protocols:
        p = R / f"novelty2_essence{tag}_summary.csv"
        if not p.exists():
            continue
        out += [f"### {title}\n"]
        k = R / f"novelty2_essence{tag}_key.json"
        if k.exists():
            out += ["Key:\n", "```json", k.read_text(), "```", ""]
        s = pd.read_csv(p)
        s["run"] = s["filter"] + s["c"].map(lambda c: "" if pd.isna(c) else f" c={int(c)}")
        out += [md(s.drop(columns=["filter", "c"]).set_index("run").T.reset_index().rename(columns={"index": "metric"}), "{:.4g}"), ""]
    return "\n".join(out) if len(out) > 2 else ""


def main():
    parts = ["# Benchmark matrix\n", "_Auto-generated by `python -m fraud.report`._\n",
             section_b1(), section_b2(), section_n1(), section_n2(), section_n2b()]
    (R / "RESULTS.md").write_text("\n".join(p for p in parts if p))
    print(f"wrote {R / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
