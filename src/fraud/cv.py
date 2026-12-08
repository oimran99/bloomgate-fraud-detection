"""Spark-distributed cross-validation primitives.

Provider-level data is small (5,410 rows) but the experiment grid is not
(8 models x 5 folds x 2 samplers, Boruta + DAE per fold). Each grid cell is an independent,
CPU-bound task, so Spark is used as a distributed task scheduler: the (broadcast) fold data is
shipped once, and `sc.parallelize(tasks).map(fn)` fans the cells out across executors.
"""
import time

import numpy as np
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .metrics import best_f1_threshold, evaluate
from .models import make_model
from .preprocess import FoldPreprocessor


def fold_preprocess_task(args):
    """Fit impute/YJ/Boruta/DAE on the training fold; return transformed train/test matrices."""
    k, X, y, tr, te, rep, boruta_kwargs, seed = args
    t0 = time.time()
    pp = FoldPreprocessor(representation=rep, boruta_kwargs=boruta_kwargs, random_state=seed).fit(X[tr], y[tr])
    return {
        "fold": k,
        "Ztr": pp.transform(X[tr]).astype(np.float32),
        "Zte": pp.transform(X[te]).astype(np.float32),
        "selected": np.where(pp.boruta_.support_)[0].tolist(),
        "boruta_iters": pp.boruta_.n_iter_,
        "prep_secs": time.time() - t0,
    }


def _with_sampler(model, sampler: str, seed: int):
    if sampler == "smote_enn":
        return ImbPipeline([("smoteenn", SMOTEENN(random_state=seed)), ("clf", model)])
    return model


def model_task(args):
    """Train one (model, fold, sampler) cell. Threshold is tuned on inner OOF predictions of the
    training fold, so the test fold is touched exactly once."""
    name, sampler, fold, Ztr, ytr, Zte, yte, seed = args
    est = _with_sampler(make_model(name, seed), sampler, seed)
    t0 = time.time()
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    oof = cross_val_predict(clone(est), Ztr, ytr, cv=inner, method="predict_proba")[:, 1]
    thr = best_f1_threshold(ytr, oof)
    est.fit(Ztr, ytr)
    fit_secs = time.time() - t0
    t1 = time.time()
    prob = est.predict_proba(Zte)[:, 1]
    pred_secs = time.time() - t1
    m = evaluate(yte, prob, thr)
    m.update(model=name, sampler=sampler, fold=fold, fit_secs=fit_secs, predict_secs=pred_secs)
    return m, prob
