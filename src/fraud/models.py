"""Model zoo with the best hyper-parameters reported by Fourkiotis & Tsadiras (2025), Table 6.
n_jobs / thread counts are pinned to 1 because Spark already runs one task per core."""
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import SMOKE
from .config import USE_GPU_PROVIDER as USE_GPU

B1_MODELS =["MLP", "LogisticRegression", "CatBoost", "RandomForest", "XGBoost", "SVM_RBF", "LightGBM", "KNN"]


# Smoke mode: same model classes, far fewer trees / epochs.
SMOKE_OVERRIDES = {
    "RandomForest": {"n_estimators": 30}, "LightGBM": {"n_estimators": 30}, "XGBoost": {"n_estimators": 30},
    "CatBoost": {"iterations": 30}, "MLP": {"max_iter": 30},
}


def make_model(name: str, seed: int = 42):
    m = _make_model(name, seed)
    if SMOKE and name in SMOKE_OVERRIDES:
        m.set_params(**SMOKE_OVERRIDES[name])
    return m


def _make_model(name: str, seed: int = 42):
    if name == "LogisticRegression":
        # penalty = L2 (sklearn default; the explicit kwarg is deprecated in sklearn >= 1.8)
        return LogisticRegression(C=3, solver="liblinear", class_weight="balanced", max_iter=2000)
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=11, weights="distance", p=2))
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=500, max_depth=16, min_samples_leaf=2, max_features="log2",
                                      class_weight="balanced", n_jobs=1, random_state=seed)
    if name == "SVM_RBF":
        return SVC(C=10, gamma=0.01, kernel="rbf", class_weight="balanced", probability=True, random_state=seed)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=600, num_leaves=63, max_depth=10, learning_rate=0.05, subsample=0.85,
                              subsample_freq=1, colsample_bytree=0.80, min_child_samples=20,
                              class_weight="balanced", verbosity=-1, n_jobs=1, random_state=seed,
                              **({"device_type": "gpu"} if USE_GPU else {}))
    if name == "XGBoost":
        return XGBClassifier(n_estimators=500, max_depth=7, learning_rate=0.05, subsample=0.85,
                             colsample_bytree=0.80, gamma=0.0, eval_metric="logloss", tree_method="hist",
                             n_jobs=1, random_state=seed, device="cuda" if USE_GPU else "cpu")
    if name == "CatBoost":
        return CatBoostClassifier(iterations=700, depth=8, learning_rate=0.05, l2_leaf_reg=3,
                                  loss_function="Logloss", verbose=False, thread_count=1, random_seed=seed,
                                  allow_writing_files=False, **({"task_type": "GPU"} if USE_GPU else {}))
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-4,
                             learning_rate_init=3e-4, max_iter=300, random_state=seed)
    raise ValueError(name)
