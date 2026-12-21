"""Signed variants adapted from the three supplied RWIFRVFL prototypes.
The original architectures and member voting are retained. Use the same
spread, signed targets and absolute reliability as the reference estimator.
"""
import numpy as np
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data
from rw_ifrvfl import ifs_triple, RWIFRVFL


def signed(X, t, k, scale, alpha):
    mu, nu, pi, _ = ifs_triple(X, t, k, scale, 50)
    score = (1.0-alpha) + alpha*mu - alpha*nu
    return mu, nu, pi, np.abs(score), np.where(score < 0, -t, t)


def solve_weighted_ridge(J, T, w, lam):
    """Minimise sum_i w_i ||J_i B - T_i||^2 + lam ||B||^2 (Steps 3, 8)."""
    s = np.sqrt(np.maximum(w, 0.))
    R = J * s[:, None]
    S = T * (s if T.ndim == 1 else s[:, None])
    n, m = R.shape
    if m <= n:
        return np.linalg.solve(R.T @ R + lam * np.eye(m), R.T @ S)
    return R.T @ np.linalg.solve(R @ R.T + lam * np.eye(n), S)

def weighted_balanced_accuracy(t, score, r):
    """Step 5. Only classes that are present are averaged."""
    correct = np.where(score >= 0, 1.0, -1.0) == t
    parts = []
    for c in (-1.0, 1.0):
        i = t == c
        if r[i].sum() > 0:
            parts.append((r[i] * correct[i]).sum() / r[i].sum())
    return float(np.mean(parts)) if parts else 0.5


def _fit_member(X, t, r, params, max_samples, n_features, seed):
    """Steps 2 to 5 for one member."""
    rng = np.random.default_rng(seed)

    # Step 2: stratified subsample without replacement
    in_bag = np.zeros(len(t), dtype=bool)
    for c in (-1.0, 1.0):
        rows = np.flatnonzero(t == c)
        n = max(1, int(round(max_samples * len(rows))))
        in_bag[rng.choice(rows, n, replace=False)] = True

    # Step 3: random features and random IFS settings
    cols = np.sort(rng.choice(X.shape[1], n_features, replace=False))
    member = RWIFRVFL(
        alpha=params['alpha'], n_hidden=params['n_hidden'], lam=params['lam'],
        k=int(rng.choice(params['k_values'])),
        sigma_scale=float(rng.choice(params['sigma_scales'])),
        random_state=int(rng.integers(2 ** 31 - 1)))

    # Step 4: train the base learner
    member.fit(X[np.ix_(in_bag, cols)], t[in_bag])

    # Step 5: check it on the samples it has not seen
    oob = np.flatnonzero(~in_bag)
    score, quality = np.empty(0), 0.5
    if len(oob):
        score = member.decision_function(X[np.ix_(oob, cols)])
        quality = weighted_balanced_accuracy(t[oob], score, r[oob])
    return member, cols, oob, score, quality


class EnsembleRWIFRVFL(ClassifierMixin, BaseEstimator):
    """
    Reliability-weighted ensemble of RWIFRVFL networks (binary).

    Parameters
    ----------
    n_estimators : int, default=50
        Number of RWIFRVFL members M.
    n_hidden : int, default=100
        Hidden neurons of each member.
    lam : float, default=1e-3
        Ridge regularisation of each member (> 0). Small values usually
        suit an ensemble: members may overfit a little, because averaging
        cancels much of it.
    max_samples : float in (0, 1], default=0.8
        Share of each class used to train a member. With 1.0 there are no
        OOB samples, so all members get equal voting weights.
    max_features : float in (0, 1], default=0.8
        Share of the features given to a member.
    k_values : tuple of int, default=(3, 5, 7, 9)
        Neighbourhood sizes to draw from.
    sigma_scales : tuple of float, default=(0.5, 1.0, 2.0)
        Spread multipliers to draw from.
    voting : {'soft', 'hard'}, default='soft'
        Weighted mean of the scores, or weighted majority vote.
    n_jobs : int or None, default=None
        Members trained in parallel. None = 1, -1 = all cores.
    random_state : int, RandomState or None, default=42

    Attributes
    ----------
    classes_ : the two class labels
    estimators_ : list of fitted RWIFRVFL members
    estimators_features_ : feature indices used by each member
    member_quality_ : q_m of each member (Step 5)
    alphas_ : voting weights, sum to 1 (Step 6)
    reliability_ : r_i of each training sample (Step 1)
    oob_score_ : OOB accuracy of the ensemble; nan without OOB samples
    """

    def __init__(self, n_estimators=50, n_hidden=100, lam=1e-3,
                 max_samples=0.8, max_features=0.8, k_values=(3, 5, 7, 9),
                 sigma_scales=(0.5, 1.0, 2.0), voting='soft', n_jobs=None,
                 random_state=42, alpha=0.75):
        self.alpha = alpha
        self.n_estimators = n_estimators
        self.n_hidden = n_hidden
        self.lam = lam
        self.max_samples = max_samples
        self.max_features = max_features
        self.k_values = k_values
        self.sigma_scales = sigma_scales
        self.voting = voting
        self.n_jobs = n_jobs
        self.random_state = random_state

    # tell scikit-learn that this is a binary-only classifier
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _more_tags(self):
        return {'binary_only': True}

    def _check_params(self):
        for name in ('n_estimators', 'n_hidden'):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        if self.lam <= 0:
            raise ValueError("lam must be greater than zero.")
        for name in ('max_samples', 'max_features'):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1].")
        if len(self.k_values) == 0 or min(self.k_values) < 1:
            raise ValueError("k_values must hold integers >= 1.")
        if len(self.sigma_scales) == 0 or min(self.sigma_scales) <= 0:
            raise ValueError("sigma_scales must hold positive numbers.")
        if self.voting not in ('soft', 'hard'):
            raise ValueError("voting must be 'soft' or 'hard'.")

    def _member_output(self, score):
        if self.voting == 'soft':
            return score
        return np.where(score >= 0, 1.0, -1.0)

    # --------------------------------------------------------------- fit
    def fit(self, X, y):
        self._check_params()
        X, y = validate_data(self, X, y, dtype=np.float64,
                             ensure_min_samples=2)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                "Only binary classification is supported. The number of "
                f"classes in y is {len(self.classes_)}, but 2 classes are "
                "needed.")
        t = np.where(y == self.classes_[1], 1.0, -1.0)

        # Step 1: reliability of every training sample
        k_mid = int(np.median(self.k_values))
        self.reliability_ = signed(
            MinMaxScaler().fit_transform(X), t, k_mid, 1., self.alpha)[3]

        # Steps 2 to 5: independent members
        seeds = check_random_state(self.random_state).randint(
            2 ** 31 - 1, size=self.n_estimators)
        n_features = max(1, int(round(self.max_features * X.shape[1])))
        params = {'alpha': self.alpha, 'n_hidden': self.n_hidden, 'lam': self.lam,
                  'k_values': self.k_values,
                  'sigma_scales': self.sigma_scales}
        fitted = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_member)(X, t, self.reliability_, params,
                                 self.max_samples, n_features, seed)
            for seed in seeds)
        self.estimators_ = [f[0] for f in fitted]
        self.estimators_features_ = [f[1] for f in fitted]
        self.member_quality_ = np.array([f[4] for f in fitted])

        # Step 6: voting weights
        alpha = np.maximum(self.member_quality_ - 0.5, 0.0)
        if alpha.sum() <= 0:
            alpha = np.ones(self.n_estimators)
        self.alphas_ = alpha / alpha.sum()

        # OOB estimate: each sample is judged only by members that did
        # not train on it
        total, used = np.zeros(len(t)), np.zeros(len(t))
        for a, (_, _, oob, score, _) in zip(self.alphas_, fitted):
            total[oob] += a * self._member_output(score)
            used[oob] += a
        seen = used > 0
        self.oob_score_ = float(np.mean(
            np.where(total[seen] >= 0, 1.0, -1.0) == t[seen]
        )) if seen.any() else float('nan')
        return self

    # -------------------------------------------------------- prediction
    def member_scores(self, X):
        """Scores f_m(x) of all members, shape (N, M)."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return np.column_stack([
            m.decision_function(X[:, cols]) for m, cols in
            zip(self.estimators_, self.estimators_features_)])

    def decision_function(self, X):
        """Step 7: ensemble score; >= 0 means classes_[1]."""
        return self._member_output(self.member_scores(X)) @ self.alphas_

    def predict(self, X):
        score = self.decision_function(X)
        return self.classes_[(score >= 0).astype(int)]

    def predict_proba(self, X):
        """Sigmoid of the score, as in RWIFRVFL (not calibrated)."""
        p = expit(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

def random_orthogonal(n_in, n_out, rng):
    """Random (n_in, n_out) matrix with orthonormal columns, or
    orthonormal rows when n_out > n_in."""
    A = rng.normal(size=(max(n_in, n_out), min(n_in, n_out)))
    Q = np.linalg.qr(A)[0]
    return Q if n_in >= n_out else Q.T


class WeightedAutoencoder:
    """One randomised autoencoder with IFS sample weights (Steps 3, 4)."""

    def __init__(self, n_code, lam):
        self.n_code = n_code
        self.lam = lam

    def fit(self, U, w, rng):
        # Step 3: random encoder, closed-form decoder
        R = random_orthogonal(U.shape[1], self.n_code, rng)
        r = rng.uniform(-1.0, 1.0, size=self.n_code)
        H = expit(U @ R + r)
        self.B_ = solve_weighted_ridge(H, U, w, self.lam)
        err = ((H @ self.B_ - U) ** 2).mean(axis=1)
        self.reconstruction_rmse_ = float(
            np.sqrt((w * err).sum() / max(w.sum(), 1e-12)))
        # statistics for Step 4
        V = U @ self.B_.T
        std = V.std(axis=0)
        self.mean_ = V.mean(axis=0)
        self.std_ = np.where(std > 1e-12, std, 1.0)
        return self

    def encode(self, U):
        # Step 4: tied weights, so the learned decoder acts as encoder
        return expit((U @ self.B_.T - self.mean_) / self.std_)


# ======================================================================
# PART C - PROPOSED ENSEMBLE
# ======================================================================

class AEEnsembleRWIFRVFL(ClassifierMixin, BaseEstimator):
    """
    Ensemble deep RWIFRVFL with autoencoder features (binary classifier).

    Parameters
    ----------
    n_layers : int, default=5
        Number of layers L, which is also the number of base classifiers.
    n_hidden : int, default=100
        Random hidden neurons per layer.
    n_code : int, default=32
        Code size of every autoencoder.
    lam_ae : float, default=0.1
        Ridge regularisation of the decoders (> 0).
    lam : float, default=0.1
        Ridge regularisation of the output layers (> 0).
    k : int, default=5
        Neighbours for the non-membership degree. Reduced automatically
        when there are fewer than k + 1 training samples.
    sigma : float or None, default=None
        Gaussian spread. None = sigma_scale * distance between centroids.
    sigma_scale : float, default=1.0
        Multiplier for the automatic spread.
    reliability_space : {'input', 'layer'}, default='input'
        Compute the IFS weights of the output layers once from X, or
        again for each layer. The autoencoders always use those from X.
    voting : {'soft', 'hard'}, default='soft'
        Average the scores, or take a majority vote.
    random_state : int, RandomState or None, default=42

    Attributes
    ----------
    classes_ : the two class labels
    layers_ : list of dict, the stored parameters of each layer
    mu_, nu_, pi_, weights_ : IFS values computed from the input space
    reconstruction_rmse_ : weighted training error of each autoencoder.
        Layer 1 rebuilds X and later layers rebuild the previous codes,
        so values from different layers are not directly comparable.
    """

    def __init__(self, n_layers=5, n_hidden=100, n_code=32, lam_ae=0.1,
                 lam=0.1, k=5, sigma=None, sigma_scale=1.0,
                 reliability_space='input', voting='soft',
                 random_state=42, alpha=0.75):
        self.alpha = alpha
        self.n_layers = n_layers
        self.n_hidden = n_hidden
        self.n_code = n_code
        self.lam_ae = lam_ae
        self.lam = lam
        self.k = k
        self.sigma = sigma
        self.sigma_scale = sigma_scale
        self.reliability_space = reliability_space
        self.voting = voting
        self.random_state = random_state

    # tell scikit-learn that this is a binary-only classifier
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _more_tags(self):
        return {'binary_only': True}

    def _check_params(self):
        for name in ('n_layers', 'n_hidden', 'n_code', 'k'):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        for name in ('lam', 'lam_ae'):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        for name, allowed in (
                ('reliability_space', ('input', 'layer')),
                ('voting', ('soft', 'hard'))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}.")

    @staticmethod
    def _hidden(Xn, G_prev, E, layer):
        """Steps 5 and 6: return G_l and J_l."""
        base = [Xn] if G_prev is None else [Xn, G_prev]
        G = expit(np.hstack(base + [E]) @ layer['A'] + layer['a'])
        return G, np.hstack(base + [G, E])

    # --------------------------------------------------------------- fit
    def fit(self, X, y):
        self._check_params()
        X, y = validate_data(self, X, y, dtype=np.float64,
                             ensure_min_samples=2)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                "Only binary classification is supported. The number of "
                f"classes in y is {len(self.classes_)}, but 2 classes are "
                "needed.")
        t = np.where(y == self.classes_[1], 1.0, -1.0)
        rng = np.random.default_rng(
            check_random_state(self.random_state).randint(2 ** 31 - 1))

        # Step 1: scaling
        self.scaler_ = MinMaxScaler().fit(X)
        Xn = self.scaler_.transform(X)

        # Step 2: IFS reliability weights
        if self.sigma is not None or self.reliability_space != 'input':
            raise ValueError('Signed protocol requires automatic spread and input-space reliability')
        self.mu_, self.nu_, self.pi_, self.weights_, t = signed(
            Xn, t, self.k, self.sigma_scale, self.alpha)
        self.targets_ = t

        self.layers_ = []
        E, G = Xn, None
        for _ in range(self.n_layers):
            layer = {}

            # Steps 3 and 4: weighted autoencoder and its codes
            layer['ae'] = WeightedAutoencoder(self.n_code, self.lam_ae)
            layer['ae'].fit(E, self.weights_, rng)
            E = layer['ae'].encode(E)

            # Steps 5 and 6: random hidden layer and output-layer input
            n_in = Xn.shape[1] + E.shape[1] + (
                0 if G is None else G.shape[1])
            layer['A'] = rng.uniform(-1, 1, size=(n_in, self.n_hidden))
            layer['a'] = rng.uniform(-1, 1, size=self.n_hidden)
            G, J = self._hidden(Xn, G, E, layer)

            w = self.weights_
            layer['weights'] = w

            # Step 8: closed-form output weights
            layer['beta'] = solve_weighted_ridge(J, t, w, self.lam)
            self.layers_.append(layer)

        self.reconstruction_rmse_ = [
            layer['ae'].reconstruction_rmse_ for layer in self.layers_]
        return self

    # -------------------------------------------------------- prediction
    def layer_scores(self, X):
        """Step 9: scores f_l(x) of all base classifiers, shape (N, L)."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        Xn = self.scaler_.transform(X)
        scores = []
        E, G = Xn, None
        for layer in self.layers_:
            E = layer['ae'].encode(E)
            G, J = self._hidden(Xn, G, E, layer)
            scores.append(J @ layer['beta'])
        return np.column_stack(scores)

    def decision_function(self, X):
        """Step 10: ensemble score; >= 0 means classes_[1]."""
        F = self.layer_scores(X)
        mean = F.mean(axis=1)
        if self.voting == 'soft':
            return mean
        # Vote margins move in steps of 2/L, so a term smaller than 1/L
        # can break ties but can never overturn a majority.
        votes = np.where(F >= 0, 1.0, -1.0).mean(axis=1)
        return votes + 0.99 * np.tanh(mean) / F.shape[1]

    def predict(self, X):
        score = self.decision_function(X)
        return self.classes_[(score >= 0).astype(int)]

    def predict_proba(self, X):
        """Sigmoid of the score, as in RWIFRVFL (not calibrated)."""
        p = expit(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

def conv1d_same(U, K, b):
    """
    1D convolution with 'same' padding (Step 3).

    U : (N, C_in, d) input     K : (C_out, C_in, size) filters
    b : (C_out,) biases        returns (N, C_out, d)
    """
    size, d = K.shape[2], U.shape[2]
    left = (size - 1) // 2
    Up = np.pad(U, ((0, 0), (0, 0), (left, size - 1 - left)))
    out = np.zeros((U.shape[0], K.shape[0], d))
    for t in range(size):
        out += K[:, :, t] @ Up[:, :, t:t + d]
    return out + b[None, :, None]


def max_pool1d(M, pool):
    """Max pooling with stride = pool; the last window may be shorter."""
    N, C, d = M.shape
    pad = -d % pool
    if pad:
        M = np.pad(M, ((0, 0), (0, 0), (0, pad)), constant_values=-np.inf)
    windows = M.reshape(N, C, -1, pool)
    return windows.max(axis=3), windows.argmax(axis=3)


def cnn_loss_and_grads(params, U, t, w, pool):
    """
    IFS-weighted logistic loss of conv -> ReLU -> max-pool -> linear,
    and its gradients. params = [K, b, v, v0], labels t in {-1, +1}.
    """
    K, b, v, v0 = params
    N, C_in, d = U.shape
    C, size = K.shape[0], K.shape[2]

    # forward pass
    Z = conv1d_same(U, K, b)
    pooled, arg = max_pool1d(np.maximum(Z, 0.0), pool)
    score = pooled.reshape(N, -1) @ v + v0[0]
    w_sum = w.sum()
    loss = (w * np.logaddexp(0.0, -t * score)).sum() / w_sum

    # backward pass
    g_score = -w * t * expit(-t * score) / w_sum
    g_v = pooled.reshape(N, -1).T @ g_score
    g_pool = (g_score[:, None] * v[None, :]).reshape(N, C, -1)
    g_win = np.zeros(pooled.shape + (pool,))
    np.put_along_axis(g_win, arg[..., None], g_pool[..., None], axis=3)
    g_Z = g_win.reshape(N, C, -1)[:, :, :d] * (Z > 0)
    left = (size - 1) // 2
    Up = np.pad(U, ((0, 0), (0, 0), (left, size - 1 - left)))
    g_K = np.stack([np.tensordot(g_Z, Up[:, :, i:i + d],
                                 axes=([0, 2], [0, 2]))
                    for i in range(size)], axis=2)
    return loss, [g_K, g_Z.sum(axis=(0, 2)), g_v,
                  np.array([g_score.sum()])]


def train_filters(U, t, w, K, b, pool, epochs, lr, batch, rng):
    """Train the filters of one layer with Adam. The linear head is only
    needed for training and is thrown away afterwards."""
    n_pooled = K.shape[0] * -(-U.shape[2] // pool)
    params = [K.copy(), b.copy(), rng.normal(0, 0.01, n_pooled),
              np.zeros(1)]
    m = [np.zeros_like(p) for p in params]
    s = [np.zeros_like(p) for p in params]
    step = 0
    w = np.clip(w, 1e-12, None)
    for _ in range(epochs):
        order = rng.permutation(len(t))
        for start in range(0, len(t), batch):
            i = order[start:start + batch]
            _, grads = cnn_loss_and_grads(params, U[i], t[i], w[i], pool)
            step += 1
            for j, g in enumerate(grads):
                m[j] = 0.9 * m[j] + 0.1 * g
                s[j] = 0.999 * s[j] + 0.001 * g ** 2
                params[j] -= (lr * (m[j] / (1 - 0.9 ** step))
                              / (np.sqrt(s[j] / (1 - 0.999 ** step)) + 1e-8))
    return params[0], params[1]


# ======================================================================
# PART C - PROPOSED ENSEMBLE
# ======================================================================

class CNNEnsembleRWIFRVFL(ClassifierMixin, BaseEstimator):
    """
    Ensemble deep RWIFRVFL with 1D CNN features (binary classifier).

    Parameters
    ----------
    n_layers : int, default=5
        Number of layers L, which is also the number of base classifiers.
    n_hidden : int, default=100
        Random hidden neurons per layer.
    n_filters : int, default=8
        Convolution filters per layer.
    kernel_size : int, default=3
        Filter length.
    pool_size : int, default=2
        Max-pooling window.
    filter_training : {'backprop', 'random'}, default='backprop'
        Train the filters layer by layer, or keep random filters.
    epochs, learning_rate, batch_size : default=30, 0.01, 64
        Adam settings; used only when filter_training='backprop'.
    lam : float, default=0.1
        Ridge regularisation of the output layers (> 0).
    k : int, default=5
        Neighbours for the non-membership degree. Reduced automatically
        when there are fewer than k + 1 training samples.
    sigma : float or None, default=None
        Gaussian spread. None = sigma_scale * distance between centroids.
    sigma_scale : float, default=1.0
        Multiplier for the automatic spread.
    reliability_space : {'input', 'layer'}, default='input'
        Compute IFS weights once from X, or again for each layer.
    voting : {'soft', 'hard'}, default='soft'
        Average the scores, or take a majority vote.
    random_state : int, RandomState or None, default=42

    Attributes
    ----------
    classes_ : the two class labels
    layers_ : list of dict, the stored parameters of each layer
    mu_, nu_, pi_, weights_ : IFS values computed from the input space
    """

    def __init__(self, n_layers=5, n_hidden=100, n_filters=8,
                 kernel_size=3, pool_size=2, filter_training='backprop',
                 epochs=30, learning_rate=0.01, batch_size=64, lam=0.1,
                 k=5, sigma=None, sigma_scale=1.0,
                 reliability_space='input', voting='soft',
                 random_state=42, alpha=0.75):
        self.alpha = alpha
        self.n_layers = n_layers
        self.n_hidden = n_hidden
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.pool_size = pool_size
        self.filter_training = filter_training
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.lam = lam
        self.k = k
        self.sigma = sigma
        self.sigma_scale = sigma_scale
        self.reliability_space = reliability_space
        self.voting = voting
        self.random_state = random_state

    # tell scikit-learn that this is a binary-only classifier
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _more_tags(self):
        return {'binary_only': True}

    def _check_params(self):
        for name in ('n_layers', 'n_hidden', 'n_filters', 'kernel_size',
                     'pool_size', 'epochs', 'batch_size', 'k'):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        if self.lam <= 0:
            raise ValueError("lam must be greater than zero.")
        for name, allowed in (
                ('filter_training', ('random', 'backprop')),
                ('reliability_space', ('input', 'layer')),
                ('voting', ('soft', 'hard'))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}.")

    # ------------------------------------------------------ layer pieces
    @staticmethod
    def _conv_input(Xn, M_prev):
        """U_1 = X,  U_l = [X ; M_(l-1)] along the channel axis."""
        U = Xn[:, None, :]
        return U if M_prev is None else np.concatenate([U, M_prev], axis=1)

    def _pool(self, M):
        return max_pool1d(M, self.pool_size)[0].reshape(M.shape[0], -1)

    @staticmethod
    def _hidden(Xn, G_prev, P, layer):
        """Steps 5 and 6: return G_l and J_l."""
        base = [Xn] if G_prev is None else [Xn, G_prev]
        G = expit(np.hstack(base + [P]) @ layer['A'] + layer['a'])
        return G, np.hstack(base + [G, P])

    # --------------------------------------------------------------- fit
    def fit(self, X, y):
        self._check_params()
        X, y = validate_data(self, X, y, dtype=np.float64,
                             ensure_min_samples=2)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                "Only binary classification is supported. The number of "
                f"classes in y is {len(self.classes_)}, but 2 classes are "
                "needed.")
        t = np.where(y == self.classes_[1], 1.0, -1.0)
        rng = np.random.default_rng(
            check_random_state(self.random_state).randint(2 ** 31 - 1))

        # Step 1: scaling
        self.scaler_ = MinMaxScaler().fit(X)
        Xn = self.scaler_.transform(X)

        # Step 2: IFS reliability weights
        if self.sigma is not None or self.reliability_space != 'input':
            raise ValueError('Signed protocol requires automatic spread and input-space reliability')
        self.mu_, self.nu_, self.pi_, self.weights_, t = signed(
            Xn, t, self.k, self.sigma_scale, self.alpha)
        self.targets_ = t

        self.layers_ = []
        M = G = None
        for _ in range(self.n_layers):
            layer = {}

            # Step 3: convolution (He initialisation, suits ReLU)
            U = self._conv_input(Xn, M)
            fan_in = U.shape[1] * self.kernel_size
            K = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(
                self.n_filters, U.shape[1], self.kernel_size))
            b = rng.uniform(-1.0, 1.0, size=self.n_filters)
            if self.filter_training == 'backprop':
                K, b = train_filters(
                    U, t, self.weights_, K, b, self.pool_size, self.epochs,
                    self.learning_rate, self.batch_size, rng)
            M = np.maximum(conv1d_same(U, K, b), 0.0)
            rms = np.sqrt((M ** 2).mean(axis=(0, 2)))
            layer['rms'] = np.where(rms > 1e-12, rms, 1.0)[None, :, None]
            layer['K'], layer['b'] = K, b
            M = M / layer['rms']

            # Step 4: pooling and scaling
            pooled = self._pool(M)
            layer['p_scaler'] = MinMaxScaler().fit(pooled)
            P = layer['p_scaler'].transform(pooled)

            # Steps 5 and 6: random hidden layer and output-layer input
            n_in = Xn.shape[1] + P.shape[1] + (
                0 if G is None else G.shape[1])
            layer['A'] = rng.uniform(-1, 1, size=(n_in, self.n_hidden))
            layer['a'] = rng.uniform(-1, 1, size=self.n_hidden)
            G, J = self._hidden(Xn, G, P, layer)

            w = self.weights_
            layer['weights'] = w

            # Step 8: closed-form output weights
            layer['beta'] = solve_weighted_ridge(J, t, w, self.lam)
            self.layers_.append(layer)
        return self

    # -------------------------------------------------------- prediction
    def layer_scores(self, X):
        """Step 9: scores f_l(x) of all base classifiers, shape (N, L)."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        Xn = self.scaler_.transform(X)
        scores = []
        M = G = None
        for layer in self.layers_:
            U = self._conv_input(Xn, M)
            M = np.maximum(conv1d_same(U, layer['K'], layer['b']),
                           0.0) / layer['rms']
            P = layer['p_scaler'].transform(self._pool(M))
            G, J = self._hidden(Xn, G, P, layer)
            scores.append(J @ layer['beta'])
        return np.column_stack(scores)

    def decision_function(self, X):
        """Step 10: ensemble score; >= 0 means classes_[1]."""
        F = self.layer_scores(X)
        mean = F.mean(axis=1)
        if self.voting == 'soft':
            return mean
        # Vote margins move in steps of 2/L, so a term smaller than 1/L
        # can break ties but can never overturn a majority.
        votes = np.where(F >= 0, 1.0, -1.0).mean(axis=1)
        return votes + 0.99 * np.tanh(mean) / F.shape[1]

    def predict(self, X):
        score = self.decision_function(X)
        return self.classes_[(score >= 0).astype(int)]

    def predict_proba(self, X):
        """Sigmoid of the score, as in RWIFRVFL (not calibrated)."""
        p = expit(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

