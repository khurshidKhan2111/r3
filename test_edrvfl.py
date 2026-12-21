"""Numerical reference tests that do not require MATLAB."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import softmax
from sklearn.base import clone
from edrvfl import EnsembleDeepRVFL, _fcm, _fuzzy


def reference(model, X, y, test):
    # Independent, literal per-row Gaussian products and direct normal equations.
    def features(Z):
        if not model.fis:
            return np.empty((len(Z), 0))
        rows = []
        for x in Z:
            mf = np.prod(np.exp(-(x - model.centers_)**2), axis=1)
            rows.append((mf / mf.sum()) * (x @ model.alpha_))
        return np.array(rows)
    F, T = features(X), features(test)
    a, b = np.c_[X, F], np.c_[test, T]
    target = (y[:, None] == model.classes_).astype(float)
    scores = []
    for w, bias, _, _ in model.layers_:
        h, q = a@w + bias, b@w + bias
        def activate(z):
            if model.activation == "selu":
                return 1.0507009873554805 * np.where(z>0, z, 1.6732632423543772*(np.exp(z)-1))
            if model.activation == "relu":
                return np.maximum(z, 0.)
            return 1 / (1 + np.exp(-z))
        if not model.fis:
            h, q = activate(h), activate(q)
        mean, sd = h.mean(0), h.std(0, ddof=1)
        sd[sd == 0] = 1
        h, q = (h-mean)/sd, (q-mean)/sd
        if model.fis:
            h, q = activate(h), activate(q)
        D = np.c_[X, h, np.ones(len(X)), F]
        B = np.linalg.solve(D.T@D + np.eye(D.shape[1])/model.C, D.T@target)
        scores.append(np.c_[test, q, np.ones(len(test)), T]@B)
        a, b = np.c_[X,h,F], np.c_[test,q,T]
    return np.array(scores)


class Tests(unittest.TestCase):
    def test_reference(self):
        rng = np.random.default_rng(88)
        for n, width in [(80, 9), (21, 32)]:
            x, z, y = rng.normal(size=(n,5)), rng.normal(size=(11,5)), np.arange(n)%3
            for fis in (None, "K", "C", "R"):
                for act in (["sigmoid"] if fis else ["selu","relu","sigmoid"]):
                    model = EnsembleDeepRVFL(width, 3, 8., act, fis, 4).fit(x, y)
                    scores = reference(model, x, y, z)
                    assert_allclose(scores, model.layer_scores(z), atol=2e-10)
                    p = (np.eye(3)[scores.argmax(2)] if fis else softmax(scores,axis=2)).mean(0)
                    assert_allclose(p, model.predict_proba(z), atol=2e-10)
                    assert_array_equal(model.predict(z), p.argmax(1))
                    assert_allclose(model.layer_scores(z[:1]), scores[:,:1], atol=2e-10)
                    assert_allclose(clone(model).fit(x,y).layer_scores(z), scores, atol=2e-10)

    def test_centers_and_stability(self):
        x = np.repeat([[0., 1.], [1., 0.]], 25, axis=0)
        c = _fcm(x, 2, np.random.default_rng(1))
        assert_allclose(c[c[:,0].argsort()], x[[0,-1]], atol=1e-6)
        assert np.isfinite(_fuzzy(x*1e5, c, np.ones((2,2)))).all()
        model = EnsembleDeepRVFL(10, 3, activation="relu").fit(x, np.arange(50)%2)
        assert np.isfinite(model.predict_proba(x)).all()

    def test_block_boundary(self):
        x = np.random.default_rng(8).normal(size=(4200,4))
        y = np.arange(len(x))%2
        model = EnsembleDeepRVFL(11, 3).fit(x,y)
        assert_allclose(model.layer_scores(x), reference(model,x,y,x), atol=1e-9)

    def test_protocol(self):
        import models, experiments
        for name in models.PHASE1_MODELS:
            configs = models.configs(name)
            assert len(configs) == 30 and configs == models.configs(name)
            for p in configs:
                assert models.build(name, **p).get_params()["random_state"] == 42
            assert sum(len(experiments.all_tasks(e,models=[name])) for e in
                       ["benchmark","label_noise","feature_noise","case_study"]) == 650


if __name__ == "__main__":
    unittest.main(verbosity=2)
