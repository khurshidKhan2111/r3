"""Three follow-up methods. Inputs have already undergone fold-local preprocessing."""
import hashlib
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.validation import validate_data
from sklearn.utils import check_random_state
from extensions import EnsembleRWIFRVFL, signed, solve_weighted_ridge, weighted_balanced_accuracy
from edrvfl import EnsembleDeepRVFL
from rw_ifrvfl import RWIFRVFL, sigmoid
import models as M

CONS, DEEP, FINE = NAMES = ("Consensus-Ensemble-RWIFRVFL", "Weighted-edRWIFRVFL",
                          "Refined-alpha-Ensemble-RWIFRVFL")
GRID = (0., .5, .55, .60, .65, .70, .75, .80, .85, .90, 1.)
K = (3, 9, 25, 50)
_vote_cache = {}


def cross_votes(X, t, seed):
    """Five plain random-feature ridge votes on each held-out row.

    Split without using class labels. A teacher never trains on its query's
    label. Cache only exact training matrices, targets and initialization.
    """
    key = (X.shape, hashlib.sha256(np.ascontiguousarray(X)).digest(),
           hashlib.sha256(np.ascontiguousarray(t)).digest(), seed)
    if key in _vote_cache:
        return _vote_cache[key]
    votes = np.zeros(len(t), dtype=int)
    rng = np.random.default_rng(seed)
    for tr, va in KFold(5, shuffle=True, random_state=seed).split(X):
        scale = MinMaxScaler().fit(X[tr])
        a, b = scale.transform(X[tr]), scale.transform(X[va])
        for _ in range(5):
            W = rng.uniform(-1, 1, (X.shape[1], 64))
            bias = rng.uniform(-1, 1, 64)
            Z = np.c_[a, sigmoid(a @ W + bias)]
            beta = solve_weighted_ridge(Z, t[tr], np.ones(len(tr)), .1)
            pred = np.c_[b, sigmoid(b @ W + bias)] @ beta
            votes[va] += np.where(pred >= 0, 1., -1.) != t[va]
    if len(_vote_cache) >= 8:
        _vote_cache.clear()
    _vote_cache[key] = votes
    return votes


class GatedEnsemble(EnsembleRWIFRVFL):
    """Same draw order as extensions._fit_member. min_votes=0 disables the gate."""
    def __init__(self, n_hidden, lam, alpha, min_votes=0, random_state=42):
        super().__init__(n_estimators=10, n_jobs=1, k_values=K, n_hidden=n_hidden,
                         lam=lam, alpha=alpha, random_state=random_state)
        self.min_votes = min_votes

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        self.classes_ = np.unique(y)
        assert len(self.classes_) == 2
        t = np.where(y == self.classes_[1], 1., -1.)
        rel = signed(MinMaxScaler().fit_transform(X), t, int(np.median(K)), 1., self.alpha)[3]
        votes = cross_votes(X, t, self.random_state) if self.min_votes else None
        seeds = check_random_state(self.random_state).randint(2**31 - 1, size=self.n_estimators)
        self.estimators_, self.estimators_features_, self.events_ = [], [], []
        qualities = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            bag = np.zeros(len(t), bool)
            for label in (-1., 1.):
                ids = np.flatnonzero(t == label)
                bag[rng.choice(ids, max(1, round(self.max_samples * len(ids))), replace=False)] = True
            rows = np.flatnonzero(bag)
            cols = np.sort(rng.choice(X.shape[1], max(1, round(self.max_features*X.shape[1])),
                                      replace=False))
            m = RWIFRVFL(alpha=self.alpha, n_hidden=self.n_hidden, lam=self.lam,
                         k=int(rng.choice(K)), sigma_scale=float(rng.choice(self.sigma_scales)),
                         random_state=int(rng.integers(2**31 - 1)))
            A, Z, labels = m._setup(X[np.ix_(rows, cols)], t[rows])
            _, _, _, w, target = signed(A, labels, m.k, m.sigma_scale, self.alpha)
            proposed = target != labels
            reverse = proposed if votes is None else proposed & (votes[rows] >= self.min_votes)
            m._solve(Z, w, np.where(reverse, -labels, labels))
            oob = np.flatnonzero(~bag)
            score = m.decision_function(X[np.ix_(oob, cols)])
            qualities.append(weighted_balanced_accuracy(t[oob], score, rel[oob]))
            self.estimators_.append(m)
            self.estimators_features_.append(cols)
            self.events_.append((rows, proposed, reverse))
        quality = np.maximum(np.asarray(qualities) - .5, 0)
        self.alphas_ = quality / quality.sum() if quality.sum() else np.full(10, .1)
        return self


class WeightedDeep(EnsembleDeepRVFL):
    """One signed input-space reliability calculation for all edRVFL readouts."""
    def __init__(self, n_hidden, n_layers, C, activation, k, sigma_scale, alpha, random_state=42):
        super().__init__(n_hidden=n_hidden, n_layers=n_layers, C=C, activation=activation,
                         random_state=random_state)
        self.k, self.sigma_scale, self.alpha = k, sigma_scale, alpha

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        self.classes_, ids = np.unique(y, return_inverse=True)
        assert len(self.classes_) == 2
        t = 2*ids - 1
        _, _, _, w, target = signed(MinMaxScaler().fit_transform(X), t, self.k,
                                    self.sigma_scale, self.alpha)
        changed = target != t
        self.events_ = [(np.arange(len(y)), changed, changed)]
        Y = np.eye(2)[(target > 0).astype(int)]
        rng = np.random.default_rng(self.random_state)
        H = F = np.empty((len(X), 0))
        self.layers_ = []
        for _ in range(self.n_layers):
            W = rng.uniform(-1., 1., (X.shape[1] + H.shape[1], self.n_hidden))
            b = rng.random(self.n_hidden)
            H, stats = self._layer(X, H, F, W, b)
            beta = solve_weighted_ridge(np.c_[X, H, np.ones(len(X))], Y, w, 1./self.C)
            self.layers_.append((W, b, stats, beta))
        return self


def candidates(name, n=30, seed=42):
    assert name in NAMES and n == 30 and seed == 42
    rng = np.random.default_rng(seed)
    # Match alpha, width and penalty for the two ensembles. Spread thresholds
    # over the active alphas while keeping inactive parameter tuples unique.
    levels = [float(a) for _ in range(3) for a in rng.permutation(GRID)][:n]
    combos = [(h, l) for h in (50, 100, 150) for l in (.001, .01, .1, 1.)]
    draws = {a: iter(rng.permutation(len(combos))) for a in GRID}
    thresholds = iter([int(v) for _ in range(10) for v in rng.permutation([3, 4, 5])])
    deep = M.configs("edRVFL") if name == DEEP else None
    out = []
    for i, a in enumerate(levels):
        h, lam = combos[next(draws[a])]
        p = dict(n_hidden=h, lam=lam, alpha=a)
        if name == CONS:
            p['min_votes'] = next(thresholds) if a > .5 else 4
        elif name == DEEP:
            p = dict(deep[i], k=int(rng.choice(K)),
                     sigma_scale=float(rng.choice([.5, 1., 1.5, 2.])), alpha=a)
        out.append(p)
    return out


def register():
    base = M.configs
    for m in NAMES:
        M.REGISTRY[m] = (WeightedDeep if m == DEEP else GatedEnsemble, {})
        if m not in M.PHASE1_MODELS:
            M.PHASE1_MODELS.append(m)
    def configs(name, n=30, seed=42):
        return (candidates if name in NAMES else base)(name, n, seed)
    M.configs = configs
