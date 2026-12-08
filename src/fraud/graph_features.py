"""Novelty 1 (part a) - link analysis of the claims network with Spark GraphFrames.

Two graphs are built from the 558k labelled Train claims plus the 135k unlabelled Kaggle Test claims
(extra network context; their providers are never trained or evaluated on, and their labels do not exist):

  G_tri  heterogeneous tripartite graph   Provider -- Beneficiary,  Provider -- Physician
         (undirected, both directions materialised)
  G_prov provider projection: providers are linked when they share >=1 beneficiary or physician
         (edge weights = #shared beneficiaries, #shared physicians)

Label-free structural features (computed once, transductively - no labels involved):
  PageRank on G_tri and G_prov, connected-component size, LPA community (G_prov), triangle count and
  local clustering coefficient, projection degree / weighted degree, beneficiary- and
  physician-sharing ratios.

Label-aware ("guilt-by-association") features must only see *training* labels, so they are computed
inside each CV fold by `label_aware_features` (scipy, driver/executor side; G_prov has 5,410 nodes):
  weighted fraud-neighbour fraction, fraud-neighbour count, LPA-community fraud rate (smoothed),
  personalised PageRank seeded on known-fraud providers.

Run:  python -m fraud.graph_features
"""
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from pyspark import StorageLevel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from . import config
from .spark_session import get_spark

LABEL_FREE = [
    "g_pagerank_tri", "g_component_size_log", "g_pagerank_prov", "g_prov_degree", "g_prov_wdeg_bene",
    "g_prov_wdeg_phys", "g_prov_phys_neighbors", "g_triangles_log", "g_clustering", "g_community_size_log",
    "g_bene_share_ratio", "g_phys_share_ratio", "g_mean_providers_per_phys", "g_mean_providers_per_bene",
]
LABEL_AWARE = ["g_nbr_fraud_frac", "g_nbr_fraud_count", "g_community_fraud_rate", "g_fraud_ppr"]


def network_claims(spark, before: str | None = None) -> DataFrame:
    """Claims that form the network: labelled Train claims + unlabelled Kaggle Test claims (label-free context).
    `before` keeps only claims that started before that date (deployment batch layer, no look-ahead)."""
    from .etl import GRAPH_COLS
    df = spark.read.parquet(config.parquet("claims")).select(*GRAPH_COLS).unionByName(
        spark.read.parquet(config.parquet("claims_unlabeled")).select(*GRAPH_COLS))
    if before:
        df = df.where(F.col("ClaimStartDt") < F.lit(before).cast("date"))
    return df


def _physician_links(claims: DataFrame) -> DataFrame:
    roles = []
    for c in ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]:
        roles.append(claims.select(F.col(c).alias("Physician"), "Provider").where(F.col(c).isNotNull()))
    out = roles[0]
    for r in roles[1:]:
        out = out.unionByName(r)
    return out.distinct()


def build_graphs(spark, claims: DataFrame):
    from graphframes import GraphFrame

    bp = claims.select("BeneID", "Provider").distinct().cache()
    dp = _physician_links(claims).cache()

    vertices = (
        bp.select(F.col("Provider").alias("id")).distinct().withColumn("type", F.lit("provider"))
        .unionByName(bp.select(F.col("BeneID").alias("id")).distinct().withColumn("type", F.lit("beneficiary")))
        .unionByName(dp.select(F.col("Physician").alias("id")).distinct().withColumn("type", F.lit("physician")))
    )
    e_bp = bp.select(F.col("BeneID").alias("src"), F.col("Provider").alias("dst"))
    e_dp = dp.select(F.col("Physician").alias("src"), F.col("Provider").alias("dst"))
    e = e_bp.unionByName(e_dp)
    edges = e.unionByName(e.select(F.col("dst").alias("src"), F.col("src").alias("dst")))
    g_tri = GraphFrame(vertices, edges)

    # Provider projection (self-joins on beneficiary and physician).
    a, b = bp.alias("a"), bp.alias("b")
    pb = (a.join(b, F.col("a.BeneID") == F.col("b.BeneID"))
          .where(F.col("a.Provider") < F.col("b.Provider"))
          .groupBy(F.col("a.Provider").alias("src"), F.col("b.Provider").alias("dst"))
          .agg(F.count("*").alias("w_bene")))
    a, b = dp.alias("a"), dp.alias("b")
    pd_ = (a.join(b, F.col("a.Physician") == F.col("b.Physician"))
           .where(F.col("a.Provider") < F.col("b.Provider"))
           .groupBy(F.col("a.Provider").alias("src"), F.col("b.Provider").alias("dst"))
           .agg(F.count("*").alias("w_phys")))
    proj = (pb.join(pd_, ["src", "dst"], "full_outer").fillna(0, ["w_bene", "w_phys"])
            .withColumn("w", F.col("w_bene") + F.col("w_phys")))
    return g_tri, proj, bp, dp


def label_free_features(spark, claims: DataFrame) -> tuple[DataFrame, DataFrame]:
    from graphframes import GraphFrame

    t0 = time.time()
    g_tri, proj, bp, dp = build_graphs(spark, claims)
    proj = proj.cache()
    providers = claims.select("Provider").distinct().cache()
    print(f"  G_tri: {g_tri.vertices.count():,} vertices, {g_tri.edges.count():,} directed edges; "
          f"G_prov: {providers.count():,} providers, {proj.count():,} undirected edges ({time.time() - t0:.0f}s)")

    # --- tripartite PageRank + connected components
    t = time.time()
    pr_tri = g_tri.pageRank(resetProbability=0.15, maxIter=10).vertices \
        .where(F.col("type") == "provider").select(F.col("id").alias("Provider"), F.col("pagerank").alias("g_pagerank_tri"))
    cc = g_tri.connectedComponents().select("id", "component")
    cc_size = cc.groupBy("component").agg(F.count("*").alias("sz"))
    comp = (cc.join(cc_size, "component").select(F.col("id").alias("Provider"), F.log1p("sz").alias("g_component_size_log")))
    print(f"  tripartite PageRank + connected components: {time.time() - t:.0f}s")

    # --- provider projection algorithms
    t = time.time()
    pv = providers.select(F.col("Provider").alias("id"))
    pe = proj.select("src", "dst")
    g_prov = GraphFrame(pv, pe.unionByName(pe.select(F.col("dst").alias("src"), F.col("src").alias("dst"))))
    pr_prov = g_prov.pageRank(resetProbability=0.15, maxIter=10).vertices.select(
        F.col("id").alias("Provider"), F.col("pagerank").alias("g_pagerank_prov"))
    lpa = g_prov.labelPropagation(maxIter=5).select(F.col("id").alias("Provider"), F.col("label").alias("g_community"))
    lpa_size = lpa.groupBy("g_community").agg(F.log1p(F.count("*")).alias("g_community_size_log"))
    tri = GraphFrame(pv, pe).triangleCount(storage_level=StorageLevel.MEMORY_AND_DISK).select(F.col("id").alias("Provider"), F.col("count").alias("triangles"))
    print(f"  projection PageRank + LPA + triangles: {time.time() - t:.0f}s")

    und = proj.select("src", "dst", "w_bene", "w_phys").unionByName(
        proj.select(F.col("dst").alias("src"), F.col("src").alias("dst"), "w_bene", "w_phys"))
    deg = und.groupBy(F.col("src").alias("Provider")).agg(
        F.count("*").alias("g_prov_degree"),
        F.sum("w_bene").alias("g_prov_wdeg_bene"),
        F.sum("w_phys").alias("g_prov_wdeg_phys"),
        F.sum((F.col("w_phys") > 0).cast("int")).alias("g_prov_phys_neighbors"),
    )

    # --- sharing ratios: how many of my beneficiaries / physicians also see other providers
    bene_np = bp.groupBy("BeneID").agg(F.count("*").alias("np"))
    phys_np = dp.groupBy("Physician").agg(F.count("*").alias("np"))
    bshare = bp.join(bene_np, "BeneID").groupBy("Provider").agg(
        F.avg((F.col("np") > 1).cast("double")).alias("g_bene_share_ratio"),
        F.avg("np").alias("g_mean_providers_per_bene"))
    pshare = dp.join(phys_np, "Physician").groupBy("Provider").agg(
        F.avg((F.col("np") > 1).cast("double")).alias("g_phys_share_ratio"),
        F.avg("np").alias("g_mean_providers_per_phys"))

    feats = (providers.join(pr_tri, "Provider", "left").join(comp, "Provider", "left")
             .join(pr_prov, "Provider", "left").join(deg, "Provider", "left")
             .join(tri, "Provider", "left").join(lpa, "Provider", "left")
             .join(lpa_size, "g_community", "left").join(bshare, "Provider", "left")
             .join(pshare, "Provider", "left")
             .fillna(0, ["g_prov_degree", "g_prov_wdeg_bene", "g_prov_wdeg_phys", "g_prov_phys_neighbors", "triangles"]))
    d = F.col("g_prov_degree")
    feats = (feats.withColumn("g_clustering", F.when(d > 1, 2.0 * F.col("triangles") / (d * (d - 1))).otherwise(0.0))
             .withColumn("g_triangles_log", F.log1p("triangles")).drop("triangles"))
    return feats, proj.select("src", "dst", "w_bene", "w_phys", "w")


# ----------------------------------------------------------------------------- label-aware (in-fold)
class ProviderGraph:
    """Sparse provider-projection adjacency, indexed consistently with a provider list."""

    def __init__(self, providers, edges: pd.DataFrame, communities=None):
        self.providers = np.asarray(providers)
        idx = {p: i for i, p in enumerate(self.providers)}
        n = len(self.providers)
        s = edges["src"].map(idx).to_numpy()
        d = edges["dst"].map(idx).to_numpy()
        w = edges["w"].to_numpy(dtype=float)
        A = sp.coo_matrix((np.r_[w, w], (np.r_[s, d], np.r_[d, s])), shape=(n, n)).tocsr()
        self.A = A
        self.B = (A > 0).astype(float)
        deg = np.asarray(A.sum(1)).ravel()
        self.deg = deg
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        self.P = sp.diags(inv) @ A  # row-stochastic transition matrix
        self.comm = None if communities is None else np.asarray(communities)

    def _features_from_seeds(self, seed_mask, known_mask, y_known, alpha=0.15, iters=30):
        n = len(self.providers)
        fraud = (seed_mask & (y_known == 1)).astype(float)
        nbr_w_fraud = self.A @ fraud
        nbr_w_known = self.A @ known_mask.astype(float)
        frac = np.divide(nbr_w_fraud, nbr_w_known, out=np.zeros(n), where=nbr_w_known > 0)
        cnt = self.B @ fraud
        # community fraud rate with Bayesian smoothing toward the global prior
        prior = fraud.sum() / max(known_mask.sum(), 1)
        if self.comm is not None:
            df = pd.DataFrame({"c": self.comm, "f": fraud, "k": known_mask.astype(float)})
            g = df.groupby("c")[["f", "k"]].transform("sum")
            comm_rate = ((g["f"] + 10 * prior) / (g["k"] + 10)).to_numpy()
        else:
            comm_rate = np.full(n, prior)
        # personalised PageRank with restart on known-fraud providers
        if fraud.sum() > 0:
            s = fraud / fraud.sum()
            r = s.copy()
            PT = self.P.T.tocsr()
            for _ in range(iters):
                r = (1 - alpha) * (PT @ r) + alpha * s
            ppr = r * n
        else:
            ppr = np.zeros(n)
        return np.c_[frac, cnt, comm_rate, ppr]

    def label_aware(self, y, train_idx, test_idx, n_inner=5, seed=config.SEED):
        """Out-of-fold features for train rows (inner K-fold: a provider never sees its own label),
        full-train-seeded features for test rows. Returns (F_train, F_test) aligned with the indices."""
        n = len(self.providers)
        y = np.asarray(y)
        out = np.zeros((n, len(LABEL_AWARE)))
        known = np.zeros(n, dtype=bool)
        known[train_idx] = True
        out[test_idx] = self._features_from_seeds(known, known, y)[test_idx]
        rng = np.random.default_rng(seed)
        perm = rng.permutation(train_idx)
        for part in np.array_split(perm, n_inner):
            m = known.copy()
            m[part] = False
            out[part] = self._features_from_seeds(m, m, y)[part]
        return out[train_idx], out[test_idx]


def label_aware_table(g: pd.DataFrame, edges: pd.DataFrame, labelled: pd.DataFrame, train_providers) -> pd.DataFrame:
    """LABEL_AWARE features for every labelled provider, using only the labels of `train_providers`
    (out-of-fold for those, train-seeded for the rest). The graph may contain unlabelled providers
    (Kaggle Test split): they carry edges and walks but are never used as labels."""
    allp = np.array(sorted(set(g["Provider"]) | set(labelled["Provider"])))
    comm = g.set_index("Provider")["g_community"].reindex(allp)
    miss = comm.isna().to_numpy()
    comm = comm.to_numpy(dtype=float)
    comm[miss] = -1.0 - np.arange(miss.sum())  # providers absent from the graph: one singleton community each
    graph = ProviderGraph(allp, edges, communities=comm)
    y = labelled.set_index("Provider")["label"].reindex(allp).fillna(0).to_numpy(dtype=int)
    is_tr = np.isin(allp, np.asarray(list(train_providers)))
    is_lab = np.isin(allp, labelled["Provider"].to_numpy())
    tr_idx, te_idx = np.where(is_tr)[0], np.where(is_lab & ~is_tr)[0]
    la_tr, la_te = graph.label_aware(y, tr_idx, te_idx)
    out = np.zeros((len(allp), len(LABEL_AWARE)))
    out[tr_idx], out[te_idx] = la_tr, la_te
    res = pd.DataFrame(out, columns=LABEL_AWARE)
    res.insert(0, "Provider", allp)
    return res[is_lab].reset_index(drop=True)


def main():
    spark = get_spark("novelty1-graph-features", graphframes=True)
    t0 = time.time()
    claims = network_claims(spark)
    n_lab = spark.read.parquet(config.parquet("claims")).select("Provider").distinct().count()
    n_all = claims.select("Provider").distinct().count()
    print(f"network: {n_lab:,} labelled + {n_all - n_lab:,} unlabelled (Kaggle Test) providers")
    feats, proj = label_free_features(spark, claims)
    feats.coalesce(1).write.mode("overwrite").parquet(config.parquet("provider_graph_features"))
    proj.coalesce(1).write.mode("overwrite").parquet(config.parquet("provider_projection_edges"))
    f = spark.read.parquet(config.parquet("provider_graph_features"))
    print(f"graph features for {f.count():,} providers in {time.time() - t0:.0f}s")
    lab = spark.read.parquet(config.parquet("provider_features")).select("Provider", "label")
    summ = (f.join(lab, "Provider").groupBy("label")
            .agg(*[F.round(F.avg(c), 4).alias(c) for c in LABEL_FREE]).toPandas().set_index("label").T)
    print("mean label-free graph feature by class (0 = legit, 1 = fraud):")
    print(summ.to_string())
    summ.to_csv(config.RESULTS_DIR / "graph_features_by_class.csv")
    spark.stop()


if __name__ == "__main__":
    main()
