"""Claim-level distributed models (Spark MLlib + XGBoost-on-Spark), shared by Baseline 2,
the graph-enriched claim model (Novelty 1) and the streaming triage engine (Novelty 2).

Base learners (Prova): RandomForest, XGBoost, SVM, Deep Learning (MLP), Isolation Forest.
Stacking ensemble: out-of-fold base predictions -> Logistic Regression meta-learner.
"""
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    LinearSVC, LogisticRegression, MultilayerPerceptronClassifier, RandomForestClassifier,
)
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.ml.functions import array_to_vector, vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf
from xgboost.spark import SparkXGBClassifier

from .config import SMOKE, USE_GPU

BASE_MODELS = ["RandomForest", "XGBoost", "SVM_RBF", "DeepLearning_MLP"]
RFF_DIM = 256


# ----------------------------------------------------------------------------- preprocessing
def fit_prep(train: DataFrame, feature_cols):
    imp_cols = [f"{c}__imp" for c in feature_cols]
    pipe = Pipeline(stages=[
        Imputer(inputCols=feature_cols, outputCols=imp_cols, strategy="median"),
        VectorAssembler(inputCols=imp_cols, outputCol="raw_features", handleInvalid="keep"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
    ])
    return pipe.fit(train)


def apply_prep(prep_model, df: DataFrame, keep_cols):
    return prep_model.transform(df).select(*keep_cols, "features")


def _rff_udf(W: np.ndarray, b: np.ndarray):
    """Random Fourier features z(x) = sqrt(2/D) cos(xW + b) approximate an RBF kernel, so a linear
    SVM on z(x) is a scalable stand-in for the RBF-SVC that cannot be trained on 558k rows."""
    scale = np.sqrt(2.0 / W.shape[1])

    @pandas_udf("array<double>")
    def rff(col: pd.Series) -> pd.Series:
        X = np.stack(col.to_numpy())
        Z = scale * np.cos(X @ W + b)
        return pd.Series(list(Z))

    return rff


def add_rff(df: DataFrame, W, b) -> DataFrame:
    return df.withColumn("rff_features", array_to_vector(_rff_udf(W, b)(vector_to_array("features"))))


# ----------------------------------------------------------------------------- base learners
def make_estimator(name: str, n_features: int, seed: int):
    if name == "RandomForest":
        return RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=10 if SMOKE else 100, maxDepth=6 if SMOKE else 12,
                                      featureSubsetStrategy="sqrt", subsamplingRate=0.8, seed=seed,
                                      probabilityCol="prob_RandomForest", rawPredictionCol="raw_RandomForest",
                                      predictionCol="pred_RandomForest")
    if name == "XGBoost":
        return SparkXGBClassifier(features_col="features", label_col="label", num_workers=1 if USE_GPU else 2,  # one GPU -> one worker
                                  n_estimators=20 if SMOKE else 300, max_depth=6, learning_rate=0.1, subsample=0.85,
                                  colsample_bytree=0.8, tree_method="hist", random_state=seed,
                                  device="cuda" if USE_GPU else "cpu", verbosity=0,
                                  probability_col="prob_XGBoost", raw_prediction_col="raw_XGBoost",
                                  prediction_col="pred_XGBoost")
    if name == "SVM_RBF":
        return LinearSVC(featuresCol="rff_features", labelCol="label", maxIter=10 if SMOKE else 100, regParam=1e-3,
                         rawPredictionCol="raw_SVM_RBF", predictionCol="pred_SVM_RBF")
    if name == "DeepLearning_MLP":
        return MultilayerPerceptronClassifier(featuresCol="features", labelCol="label",
                                              layers=[n_features, 64, 32, 2], maxIter=20 if SMOKE else 150, blockSize=512,
                                              seed=seed, probabilityCol="prob_DeepLearning_MLP",
                                              rawPredictionCol="raw_DeepLearning_MLP",
                                              predictionCol="pred_DeepLearning_MLP")
    raise ValueError(name)


def to_prob(df: DataFrame, name: str) -> DataFrame:
    """Normalise every model's output to a single `p_<name>` fraud-probability column."""
    if name == "SVM_RBF":  # margin -> (0,1) via logistic link
        p = 1 / (1 + F.exp(-vector_to_array(f"raw_{name}")[1]))
    else:
        p = vector_to_array(f"prob_{name}")[1]
    return df.withColumn(f"p_{name}", p).drop(f"prob_{name}", f"raw_{name}", f"pred_{name}")


class ClaimEnsemble:
    """Fits base learners + LR stacking meta-learner. `fold_col` defines the OOF folds used to build
    meta-features (provider-grouped folds keep the meta-learner leakage-free)."""

    def __init__(self, n_features: int, seed: int = 42, models=BASE_MODELS, n_meta_folds: int = 3):
        self.n_features = n_features
        self.seed = seed
        self.models = list(models)
        self.k = n_meta_folds
        rng = np.random.default_rng(seed)
        gamma = 1.0 / n_features
        self.W = rng.normal(0, np.sqrt(2 * gamma), (n_features, RFF_DIM))
        self.b = rng.uniform(0, 2 * np.pi, RFF_DIM)
        self.fitted = {}
        self.meta = None
        self.threshold = 0.5
        self.fit_secs = {}

    def _inputs(self, df):
        return add_rff(df, self.W, self.b) if "SVM_RBF" in self.models else df

    def _fit_bases(self, df):
        import time
        out = {}
        for name in self.models:
            t0 = time.time()
            out[name] = make_estimator(name, self.n_features, self.seed).fit(df)
            self.fit_secs[name] = self.fit_secs.get(name, 0.0) + time.time() - t0
        return out

    def predict_bases(self, df, fitted=None):
        fitted = fitted or self.fitted
        df = self._inputs(df)
        for name in self.models:
            df = to_prob(fitted[name].transform(df), name)
        return df.drop("rff_features") if "rff_features" in df.columns else df

    def fit(self, train: DataFrame, fold_col: str):
        from .metrics import best_f1_threshold
        train = train.cache()
        pcols = [f"p_{m}" for m in self.models]
        oof_parts = []
        for k in range(self.k):
            tr = self._inputs(train.filter(F.col(fold_col) != k))
            fitted_k = self._fit_bases(tr)
            oof_parts.append(self.predict_bases(train.filter(F.col(fold_col) == k), fitted_k)
                             .select("label", *pcols))
        oof = oof_parts[0]
        for p in oof_parts[1:]:
            oof = oof.unionByName(p)
        oof = VectorAssembler(inputCols=pcols, outputCol="meta_features").transform(oof).cache()
        self.meta = LogisticRegression(featuresCol="meta_features", labelCol="label",
                                       probabilityCol="prob_meta", rawPredictionCol="raw_meta",
                                       predictionCol="pred_meta").fit(oof)
        mp = self.meta.transform(oof).select("label", vector_to_array("prob_meta")[1].alias("p")).toPandas()
        self.threshold = best_f1_threshold(mp["label"].to_numpy(), mp["p"].to_numpy())
        self.oof_base = oof.select("label", *pcols).toPandas()
        self.fit_secs = {}  # report wall-clock of the final (full-train) fits only
        self.fitted = self._fit_bases(self._inputs(train))
        train.unpersist()
        return self

    # -- persistence (HDFS-friendly: every sub-model uses MLlib's own writer) -------------
    def save(self, spark, path: str):
        import json
        for name, m in self.fitted.items():
            m.write().overwrite().save(f"{path}/{name}")
        self.meta.write().overwrite().save(f"{path}/meta")
        info = {"models": self.models, "threshold": self.threshold, "n_features": self.n_features, "seed": self.seed}
        spark.createDataFrame([(json.dumps(info),)], "v string").coalesce(1).write.mode("overwrite").text(f"{path}/info")

    @classmethod
    def load(cls, spark, path: str):
        import json
        from pyspark.ml.classification import (
            LinearSVCModel, LogisticRegressionModel, MultilayerPerceptronClassificationModel,
            RandomForestClassificationModel,
        )
        from xgboost.spark import SparkXGBClassifierModel
        info = json.loads(spark.read.text(f"{path}/info").first()[0])
        ens = cls(info["n_features"], seed=info["seed"], models=info["models"])  # RFF W,b re-derived from seed
        loaders = {"RandomForest": RandomForestClassificationModel, "XGBoost": SparkXGBClassifierModel,
                   "SVM_RBF": LinearSVCModel, "DeepLearning_MLP": MultilayerPerceptronClassificationModel}
        ens.fitted = {m: loaders[m].load(f"{path}/{m}") for m in ens.models}
        ens.meta = LogisticRegressionModel.load(f"{path}/meta")
        ens.threshold = info["threshold"]
        return ens

    def transform(self, df: DataFrame) -> DataFrame:
        pcols = [f"p_{m}" for m in self.models]
        out = self.predict_bases(df)
        out = VectorAssembler(inputCols=pcols, outputCol="meta_features").transform(out)
        out = self.meta.transform(out).withColumn("p_Stacking", vector_to_array("prob_meta")[1])
        return out.drop("meta_features", "prob_meta", "raw_meta", "pred_meta")


# ----------------------------------------------------------------------------- isolation forest
def isolation_forest_scores(spark, train_p: DataFrame, test_p: DataFrame, seed=42, sample_rows=None):
    """Unsupervised Isolation Forest: fit on a driver-side sample, score the full test set in parallel
    with a pandas UDF (model shipped once to executors via broadcast)."""
    from sklearn.ensemble import IsolationForest
    sample_rows = sample_rows or (10_000 if SMOKE else 60_000)
    frac = min(1.0, sample_rows / max(1, train_p.count()))
    sample = train_p.sample(False, frac, seed).select(vector_to_array("features").alias("f"), "label").toPandas()
    Xs = np.stack(sample["f"].to_numpy())
    contamination = float(sample["label"].mean())
    iso = IsolationForest(n_estimators=50 if SMOKE else 200, contamination="auto", random_state=seed, n_jobs=-1).fit(Xs)
    train_scores = -iso.score_samples(Xs)
    thr = float(np.quantile(train_scores, 1 - contamination))
    bc = spark.sparkContext.broadcast(iso)

    @pandas_udf("double")
    def score(col: pd.Series) -> pd.Series:
        return pd.Series(-bc.value.score_samples(np.stack(col.to_numpy())))

    out = test_p.withColumn("p_IsolationForest", score(vector_to_array("features")))
    return out, thr


# ----------------------------------------------------------------------------- distributed SHAP
def distributed_shap(spark, xgb_model, df: DataFrame, feature_names) -> pd.DataFrame:
    """Exact TreeSHAP for the XGBoost model computed partition-by-partition on the executors
    (booster broadcast once, `pred_contribs=True`), then reduced to global mean |SHAP|."""
    booster = xgb_model.get_booster()
    raw = bytes(booster.save_raw("ubj"))
    bc = spark.sparkContext.broadcast(raw)
    names = list(feature_names)

    def shap_partition(it):
        import xgboost as xgb
        b = xgb.Booster()
        b.load_model(bytearray(bc.value))
        for pdf in it:
            if len(pdf) == 0:
                continue
            X = np.stack(pdf["f"].to_numpy())
            contrib = b.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]  # drop bias term
            yield pd.DataFrame({"feature": names, "abs_sum": np.abs(contrib).sum(0),
                                "signed_sum": contrib.sum(0), "n": len(X)})

    res = (df.select(vector_to_array("features").alias("f"))
           .mapInPandas(shap_partition, "feature string, abs_sum double, signed_sum double, n long")
           .groupBy("feature").agg(F.sum("abs_sum").alias("abs_sum"), F.sum("signed_sum").alias("signed_sum"),
                                   F.sum("n").alias("n"))
           .toPandas())
    res["mean_abs_shap"] = res["abs_sum"] / res["n"]
    res["mean_shap"] = res["signed_sum"] / res["n"]
    return res.sort_values("mean_abs_shap", ascending=False)[["feature", "mean_abs_shap", "mean_shap"]]
