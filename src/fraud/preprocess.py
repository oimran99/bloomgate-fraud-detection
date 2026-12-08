"""Leakage-safe preprocessing stack of Fourkiotis & Tsadiras (2025), fitted strictly inside each CV fold:

    median imputation -> Yeo-Johnson power transform -> Boruta selection -> Denoising Autoencoder (latent)

All components follow the scikit-learn fit/transform API so they run unchanged inside Spark tasks.
"""
import numpy as np
from scipy.stats import binom
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PowerTransformer

from .config import SMOKE


class Boruta(BaseEstimator, TransformerMixin):
    """Boruta all-relevant feature selection (Kursa & Rudnicki, 2010).

    Each round shuffles every still-undecided feature into a "shadow" copy, fits a random forest
    and records a *hit* when a real feature beats the best shadow. A two-sided binomial test
    (Bonferroni-corrected) then accepts / rejects features.
    Paper settings: RF with 500 trees, balanced classes, 100 iterations, alpha = 0.05.
    """

    def __init__(self, n_estimators=500, max_depth=7, max_iter=100, alpha=0.05, min_features=5,
                 random_state=42, n_jobs=1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_iter = max_iter
        self.alpha = alpha
        self.min_features = min_features
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        n_feat = X.shape[1]
        status = np.zeros(n_feat, dtype=int)  # 0 tentative, 1 accepted, -1 rejected
        hits = np.zeros(n_feat)
        it = 0
        for it in range(1, self.max_iter + 1):
            idx = np.where(status >= 0)[0]
            real = X[:, idx]
            shadow = rng.permuted(real, axis=0)
            rf = RandomForestClassifier(
                n_estimators=self.n_estimators, max_depth=self.max_depth, class_weight="balanced",
                n_jobs=self.n_jobs, random_state=int(rng.integers(1 << 31)),
            ).fit(np.hstack([real, shadow]), y)
            imp = rf.feature_importances_
            hits[idx] += imp[: len(idx)] > imp[len(idx):].max()
            tent = np.where(status == 0)[0]
            if len(tent) == 0:
                break
            a = self.alpha / n_feat
            p_acc = binom.sf(hits[tent] - 1, it, 0.5)
            p_rej = binom.cdf(hits[tent], it, 0.5)
            status[tent[p_acc < a]] = 1
            status[tent[p_rej < a]] = -1
        self.n_iter_ = it
        self.hits_ = hits
        self.status_ = status
        support = status == 1
        if support.sum() < self.min_features:  # fall back to strongest tentative/rejected features
            order = np.argsort(-hits)
            support = np.zeros(n_feat, dtype=bool)
            support[order[: self.min_features]] = True
        self.support_ = support
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.support_]


class DenoisingAutoencoder(BaseEstimator, TransformerMixin):
    """Symmetric DAE (in -> hidden -> latent -> hidden -> in) trained to reconstruct clean inputs
    from Gaussian-corrupted copies; `transform` returns the latent (bottleneck) activations."""

    def __init__(self, latent_dim=16, hidden_dim=64, noise_std=0.15, n_copies=3, max_iter=30 if SMOKE else 300,
                 random_state=42):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.noise_std = noise_std
        self.n_copies = n_copies
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        clean = np.vstack([X] * self.n_copies)
        noisy = clean + rng.normal(0.0, self.noise_std, clean.shape)
        self.net_ = MLPRegressor(
            hidden_layer_sizes=(self.hidden_dim, self.latent_dim, self.hidden_dim), activation="tanh",
            alpha=1e-4, learning_rate_init=1e-3, max_iter=self.max_iter, early_stopping=True,
            random_state=self.random_state,
        ).fit(noisy, clean)
        return self

    def transform(self, X):
        h = np.asarray(X, dtype=float)
        for W, b in zip(self.net_.coefs_[:2], self.net_.intercepts_[:2]):
            h = np.tanh(h @ W + b)
        return h


class FoldPreprocessor(BaseEstimator, TransformerMixin):
    """impute -> Yeo-Johnson -> Boruta -> (optional) DAE, fitted on the training fold only."""

    def __init__(self, representation="dae", boruta_kwargs=None, dae_kwargs=None, random_state=42):
        self.representation = representation
        self.boruta_kwargs = boruta_kwargs
        self.dae_kwargs = dae_kwargs
        self.random_state = random_state

    def fit(self, X, y):
        self.imputer_ = SimpleImputer(strategy="median").fit(X)
        Xi = self.imputer_.transform(X)
        self.power_ = PowerTransformer(method="yeo-johnson", standardize=True).fit(Xi)
        Xp = self.power_.transform(Xi)
        self.boruta_ = Boruta(random_state=self.random_state, **(self.boruta_kwargs or {})).fit(Xp, y)
        Xb = self.boruta_.transform(Xp)
        self.dae_ = None
        if self.representation == "dae":
            self.dae_ = DenoisingAutoencoder(random_state=self.random_state, **(self.dae_kwargs or {})).fit(Xb)
        return self

    def transform(self, X):
        Z = self.boruta_.transform(self.power_.transform(self.imputer_.transform(X)))
        return self.dae_.transform(Z) if self.dae_ is not None else Z
