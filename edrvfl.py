"""Ensemble deep RVFL and edRVFL-FIS. See PHASE1.md and edRVFL-notice.txt.

Shi et al. (2021), doi:10.1016/j.patcog.2021.107978, MRVFLtrain/predict.
Sajid et al. (2025), doi:10.1109/TFUZZ.2024.3411614, edRVFL_FIS_*.
The caller supplies the training-fold-preprocessed matrix.
"""
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_is_fitted, validate_data


def _fcm(X, count, rng, max_iter=100, tol=1e-5):
    """Euclidean fuzzy c-means with exponent 2, as in MATLAB fcm."""
    u = rng.random((len(X), count))
    u /= u.sum(axis=1, keepdims=True)
    previous = np.inf
    for _ in range(max_iter):
        weights = u * u
        centers = (weights.T @ X) / weights.sum(axis=0)[:, None]
        d2 = cdist(X, centers, "sqeuclidean")
        objective = (weights * d2).sum()
        if abs(previous - objective) < tol:
            break
        previous = objective
        # Split membership evenly among exactly coincident centers.
        zero = d2 == 0
        u = 1.0 / np.maximum(d2, 1e-150)
        exact = zero.any(axis=1)
        u[exact] = zero[exact]
        u /= u.sum(axis=1, keepdims=True)
    return centers


def _fuzzy(X, centers, alpha):
    # In the published MATLAB train and test scripts F and G are identical.
    return softmax(-cdist(X, centers, "sqeuclidean"), axis=1) * (X @ alpha)


def _activate(z, kind):
    if kind == "sigmoid":
        expit(z, out=z)
    elif kind == "relu":
        np.maximum(z, 0, out=z)
    elif kind == "selu":
        negative = z < 0
        z[negative] = 1.6732632423543772 * np.expm1(z[negative])
        z *= 1.0507009873554805
    else:
        raise ValueError(kind)


def _ridge(X, H, F, Y, C):
    """l2_weights.m with regularized intercept and primal/dual switch."""
    n, d = len(X), X.shape[1] + H.shape[1] + 1 + F.shape[1]
    def design(i, j):
        return np.column_stack((X[i:j], H[i:j], np.ones(j-i), F[i:j]))
    if C == 0:
        return np.linalg.pinv(design(0, n)) @ Y
    if n <= d:
        A = design(0, n)
        G = A @ A.T
        G.flat[::n+1] += 1.0 / C
        return A.T @ solve(G, Y, assume_a="pos")
    G, rhs = np.zeros((d, d)), np.zeros((d, Y.shape[1]))
    for i in range(0, n, 4096):
        j = min(n, i+4096)
        A = design(i, j)
        G += A.T @ A
        rhs += A.T @ Y[i:j]
    G.flat[::d+1] += 1.0 / C
    return solve(G, rhs, assume_a="pos")


class EnsembleDeepRVFL(ClassifierMixin, BaseEstimator):
    """Use fis=None for edRVFL or 'K', 'C', 'R' for the three FIS variants."""
    def __init__(self, n_hidden=256, n_layers=3, C=1., activation="sigmoid",
                 fis=None, n_rules=15, random_state=42):
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.C = C
        self.activation = activation
        self.fis = fis
        self.n_rules = n_rules
        self.random_state = random_state

    def _features(self, X, rng=None):
        if self.fis is None:
            return np.empty((len(X), 0))
        if rng is not None:
            if not 1 <= self.n_rules <= len(X):
                raise ValueError("Invalid number of rules")
            self.alpha_ = rng.random((X.shape[1], self.n_rules))
            if self.fis == "K":
                self.centers_ = KMeans(self.n_rules, init="k-means++", n_init=1,
                                       max_iter=100, tol=0., random_state=self.random_state
                                       ).fit(X).cluster_centers_
            elif self.fis == "C":
                self.centers_ = _fcm(X, self.n_rules, rng)
            elif self.fis == "R":
                self.centers_ = X[rng.choice(len(X), self.n_rules, replace=False)].copy()
            else:
                raise ValueError("Unknown FIS variant")
        return _fuzzy(X, self.centers_, self.alpha_)

    def _layer(self, X, previous, F, W, b, stats=None):
        # Keep a single hidden matrix during large outer refits.
        H = previous if previous.shape[1] else np.empty((len(X), self.n_hidden))
        for i in range(0, len(X), 4096):
            sl = slice(i, i+4096)
            H[sl] = np.column_stack((X[sl], previous[sl], F[sl])) @ W + b
        if self.fis is None:  # normal_type 1
            _activate(H, self.activation)
        if stats is None:
            mean = H.mean(axis=0)
            H -= mean
            std = np.sqrt(np.einsum("ij,ij->j", H, H) / (len(X)-1))
            std[std == 0] = 1.
            stats = (mean, std)
        else:
            H -= stats[0]
        H /= stats[1]
        if self.fis is not None:  # normal_type 0
            _activate(H, self.activation)
        return H, stats

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64, ensure_min_samples=2)
        self.classes_, ids = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2 or min(self.n_hidden, self.n_layers) < 1 or self.C < 0:
            raise ValueError("Check classes, dimensions and regularization")
        Y = np.eye(len(self.classes_))[ids]
        # Independent streams keep the random features reproducible across folds.
        F = self._features(X, np.random.default_rng(self.random_state))
        rng = np.random.default_rng(self.random_state)
        H = np.empty((len(X), 0))
        self.layers_ = []
        for _ in range(self.n_layers):
            W = rng.uniform(-1., 1., (X.shape[1]+H.shape[1]+F.shape[1], self.n_hidden))
            b = rng.random(self.n_hidden)
            H, stats = self._layer(X, H, F, W, b)
            beta = _ridge(X, H, F, Y, self.C)
            self.layers_.append((W, b, stats, beta))
        return self

    def layer_scores(self, X):
        check_is_fitted(self, "layers_")
        X = validate_data(self, X, dtype=np.float64, reset=False)
        F = self._features(X)
        H = np.empty((len(X), 0))
        scores = []
        for W, b, stats, beta in self.layers_:
            H, _ = self._layer(X, H, F, W, b, stats)
            scores.append(np.column_stack((X, H, np.ones(len(X)), F)) @ beta)
        return np.stack(scores)

    def predict_proba(self, X):
        scores = self.layer_scores(X)
        if self.fis is None:
            return softmax(scores, axis=2).mean(axis=0)
        # Vote shares, not calibrated posterior estimates. argmax breaks ties
        # toward the first sorted class, as in majorityVoting.m.
        return np.eye(len(self.classes_))[scores.argmax(axis=2)].mean(axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
