"""Does reliability weighting help the ensemble? Run in the pinned upstream checkout with the r3 overlay.

Four versions of the ten-member ensemble (focus_models.GatedEnsemble). Only the weighting differs.
  Ens-RVFL      alpha = 0. No weights and no label correction, so plain bagged RVFL.
  Ens-RW        alpha tuned. Weights and label correction, the proposed ensemble.
  Ens-RW-keep   the settings of Ens-RW, but labels are never changed.
  Ens-RW-fixed  alpha = 0.75, the original default, so no search budget goes to alpha.
WedRVFL is the weighted edRVFL of Shi et al. (2022), doi:10.1016/j.patcog.2022.108879.

All use the longer penalty ranges of noise14.py. Tuned alpha and WedRVFL have 30 settings. The two
ensembles with fixed alpha have 24, which is every combination of width and penalty.

Draw 0 uses the earlier seeds, 14 benchmarks, clean and five label-noise levels. At 30% and 40% the
ensembles, RVFL-ext and RW-IFRVFL-ext are repeated with new noise and new random weights, for 10 draws
in all on the nine small benchmarks and 3 on the five large ones. Outer folds never change.

Comparisons fixed before this run, all on accuracy averaged over 30% and 40% label noise and over
draws, 14 benchmarks, exact two-sided signed-rank test. Primary: Ens-RW against Ens-RVFL. The pairs in
SECONDARY are Holm-adjusted among themselves. Comparisons with other methods use draw 0.

python ensemble14.py check | fit SHARD | report
"""
import noise14 as N  # Sets the thread limits and registers the earlier models first.
import ast
import io
import platform
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.utils.validation import validate_data
import datasets as D
import evaluate as E
import experiments as EX
import focus_models as F
import models as M
import rvfl_variants
import rw_ifrvfl
from edrvfl import EnsembleDeepRVFL
from extensions import solve_weighted_ridge

SHARDS, WORKERS = 60, 4
ENS = ["Ens-RVFL", "Ens-RW", "Ens-RW-keep", "Ens-RW-fixed"]
SINGLE = ["RVFL-ext", "RW-IFRVFL-ext"]
PRIMARY = ("Ens-RW", "Ens-RVFL")
SECONDARY = [("Ens-RW-keep", "Ens-RVFL"), ("Ens-RW-fixed", "Ens-RVFL"), ("Ens-RW", "Ens-RW-keep"),
             ("RW-IFRVFL-ext", "RVFL-ext"), ("Ens-RVFL", "RVFL-ext")]
HIGH = [.3, .4]
KEY = ["dataset", "model", "label_noise", "draw", "fold"]
METRICS = N.METRICS
PENALTIES = [.001, .01, .1, 1.]+N.STRONGER["lam"]
PARTS, OUT, LAST = Path("ensemble14_parts"), Path("ensemble14_results"), Path("../last/folds.csv")
INIT = [42]  # Seed of the random weights, set for every fold.


class WedRVFL(EnsembleDeepRVFL):
    """edRVFL with sample weights in each readout from the second layer on.

    Samples that the previous layer classified correctly get omega_r in (0, 1]. The rest share omega_w,
    chosen so that all weights sum to n. omega_r = 1 is plain edRVFL. The Python code in the authors'
    archive computes omega_w this way but leaves the other weights unchanged. This follows the paper.
    """
    def __init__(self, n_hidden, n_layers, C, activation, omega_r, random_state=42):
        super().__init__(n_hidden=n_hidden, n_layers=n_layers, C=C, activation=activation,
                         random_state=random_state)
        self.omega_r = omega_r

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        self.classes_, ids = np.unique(y, return_inverse=True)
        n, Y = len(X), np.eye(len(self.classes_))[ids]
        rng = np.random.default_rng(self.random_state)
        H = none = np.empty((n, 0))
        w = np.ones(n)
        self.layers_ = []
        for _ in range(self.n_layers):
            W = rng.uniform(-1., 1., (X.shape[1]+H.shape[1], self.n_hidden))
            b = rng.random(self.n_hidden)
            H, stats = self._layer(X, H, none, W, b)
            design = np.c_[X, H, np.ones(n)]
            beta = solve_weighted_ridge(design, Y, w, 1./self.C)
            self.layers_.append((W, b, stats, beta))
            wrong = (design@beta).argmax(1) != ids
            w = np.ones(n)
            if wrong.any():
                w[~wrong] = self.omega_r
                w[wrong] = (n-(~wrong).sum()*self.omega_r)/wrong.sum()
        return self


def add(name, build):
    M.REGISTRY[name] = (build, {})
    M.PHASE1_MODELS.append(name)  # Stop on any failed inner fit.


# More than five of the five votes can never disagree, so min_votes=6 keeps every label.
add("Ens-RVFL", lambda **p: F.GatedEnsemble(alpha=0., random_state=INIT[0], **p))
add("Ens-RW", lambda **p: F.GatedEnsemble(random_state=INIT[0], **p))
add("Ens-RW-keep", lambda **p: F.GatedEnsemble(min_votes=6, random_state=INIT[0], **p))
add("Ens-RW-fixed", lambda **p: F.GatedEnsemble(alpha=.75, random_state=INIT[0], **p))
add("WedRVFL", lambda **p: WedRVFL(random_state=INIT[0], **p))
_single = {"RVFL-ext": lambda **p: rvfl_variants.FuzzyRVFL(variant="rvfl", random_state=INIT[0], **p),
           "RW-IFRVFL-ext": lambda **p: rw_ifrvfl.RWIFRVFL(random_state=INIT[0], **p)}
for _m, _build in _single.items():
    M.REGISTRY[_m] = (_build, M.REGISTRY[_m][1])
F.register()
_configs = M.configs


def configs(name, n=30, seed=42):
    if name in ("Ens-RVFL", "Ens-RW-fixed"):
        return [dict(n_hidden=h, lam=v) for h in (50, 100, 150) for v in PENALTIES]
    rng = np.random.default_rng(seed)
    if name == "WedRVFL":  # The settings of edRVFL-ext, cycling evenly through omega_r.
        omega = [float(v) for _ in range(n) for v in rng.permutation([.2, .4, .6, .8, 1.])]
        return [dict(p, omega_r=v) for p, v in zip(_configs("edRVFL-ext", n, seed), omega)]
    if name in ENS:  # The settings of the earlier refined ensemble, cycling evenly through the penalties.
        order = [float(v) for _ in range(n) for v in rng.permutation(PENALTIES)][:n]
        out = []
        for p in F.candidates(F.FINE):
            i = next(i for i, v in enumerate(order) if dict(p, lam=v) not in out)
            out.append(dict(p, lam=order.pop(i)))
        return out
    return _configs(name, n, seed)


M.configs = configs


def draws(dataset):
    return 3 if dataset in D.LARGE else 10


def tasks():
    first = [(d, m, ln, 0, f) for d in D.BENCHMARK for m in ENS+["WedRVFL"]
             for ln in [0.]+EX.NOISE_LEVELS for f in range(10)]
    more = [(d, m, ln, r, f) for d in D.BENCHMARK for m in ENS+SINGLE for ln in HIGH
            for r in range(1, draws(d)) for f in range(10)]
    return first+more


# Mean seconds per fold of the refined ensemble and edRVFL in the earlier runs. Used for placement only.
SECONDS = {"adult": (166, 59), "australian": (10, 11), "breast": (7, 7), "diabetes": (190, 36), "heart": (6, 5),
           "horse-colic": (9, 7), "ionosphere": (6, 6), "magic": (27, 37), "mammographic": (8, 12),
           "monk-2": (6, 6), "mushroom": (45, 44), "phoneme": (26, 66), "pima": (7, 9), "wisconsin": (8, 11)}


def cost(t):
    if t[1] in SINGLE:
        return N.cost(("label_noise", t[0], t[1], t[2], 0., t[4]))
    return SECONDS[t[0]][t[1] == "WedRVFL"]*1.2


def plan():
    bins, load = [[] for _ in range(SHARDS*WORKERS)], np.zeros(SHARDS*WORKERS)
    for t in sorted(tasks(), key=lambda t: (-cost(t), t)):
        j = int(load.argmin())
        bins[j].append(t)
        load[j] += cost(t)
    return bins, load


def run_fold(t, X, y):
    """evaluate.run_outer without its fixed seeds. Draw 0 gives the same numbers."""
    ds, name, ln, draw, f = t
    INIT[0], seed = 42+1000*draw, 42+f+1000*draw
    rw_ifrvfl.clear_cache()
    rvfl_variants._D2_CACHE.clear()
    F._vote_cache.clear()
    tr, te = E.outer_splits(ds, y)[f]
    params, inner, tune_s = E.tune(name, X, y, tr, ln, 0., seed)
    row = E.fit_score(name, dict(params), X.iloc[tr], E.flip_labels(y[tr], ln, seed), X.iloc[te], y[te], 0., seed)
    return dict(zip(KEY, t), train_n=len(tr), params=repr(params), inner_f1=inner, tune_s=tune_s, **row)


def run_slot(batch):
    rows, errors, last = [], [], None
    for t in batch:
        start = time.perf_counter()
        try:
            if t[0] != last:
                assert Path("splits", t[0]+".npz").is_file(), t[0]
                X, y, _ = D.load(t[0])
                last = t[0]
            row = run_fold(t, X, y)
            assert np.isfinite([row[k] for k in METRICS+["inner_f1"]]).all()
            rows.append(dict(row, host_cpu=platform.processor(), host_cores=os.cpu_count(),
                             host_os=platform.platform(), python=platform.python_version()))
        except Exception as e:
            errors.append(f"{t}: {e!r}")
        print(t, round(time.perf_counter()-start, 1), "s", flush=True)
    return rows, errors


def fit(shard):
    assert 0 <= shard < SHARDS
    with ProcessPoolExecutor(WORKERS) as pool:
        done = list(pool.map(run_slot, plan()[0][shard*WORKERS:(shard+1)*WORKERS]))
    PARTS.mkdir(exist_ok=True)
    pd.DataFrame(sum([r for r, _ in done], [])).to_csv(PARTS/f"part-{shard:03d}.csv", index=False)
    errors = sum([e for _, e in done], [])
    if errors:
        sys.exit("\n".join(["Failed folds"]+errors))


def refined():
    """Folds of the refined ensemble from the earlier three-method run, with its shorter penalty range."""
    with zipfile.ZipFile(N.ZIP) as z:
        df = pd.read_csv(io.BytesIO(z.read("r3-code-results/results/focus-14-results/all_folds.csv")))
    df = df[(df.model == F.FINE) & (df.seed == 42) & (df.feat_noise == 0)]
    assert len(df) == 840
    return df.assign(draw=0)


def check():
    todo = tasks()
    assert len(todo) == len(set(todo)) == 15120
    bins, load = plan()
    assert sorted(sum(bins, [])) == sorted(todo) and min(map(len, bins)) > 0
    for m, n in [("Ens-RVFL", 24), ("Ens-RW-fixed", 24), ("Ens-RW", 30), ("Ens-RW-keep", 30), ("WedRVFL", 30)]:
        found = M.configs(m)
        assert len(found) == len({repr(sorted(p.items())) for p in found}) == n, m
    assert M.configs("Ens-RW") == M.configs("Ens-RW-keep")
    # Earlier folds must come back exactly from the same code.
    old = pd.concat([refined(), pd.read_csv(LAST).assign(draw=0)], ignore_index=True)
    for t in [("heart", F.FINE, .4, 0, 3), ("monk-2", F.FINE, .3, 0, 2), ("pima", "RVFL-ext", .4, 0, 1),
              ("heart", "RW-IFRVFL-ext", .3, 0, 5)]:
        (row,), errors = run_slot([t])
        ref = old[np.logical_and.reduce([old[k] == v for k, v in zip(KEY, t)])]
        assert not errors and len(ref) == 1, (t, errors, len(ref))
        ref = ref.iloc[0]
        assert ast.literal_eval(row["params"]) == ast.literal_eval(ref.params), t
        np.testing.assert_allclose([row[k] for k in METRICS], ref[METRICS].astype(float), atol=1e-9, err_msg=str(t))
    # The five new models run.
    rows, errors = run_slot([("heart", m, .4, 1, 0) for m in ENS+["WedRVFL"]])
    assert len(rows) == 5 and not errors, errors
    print(f"Checked 15,120 folds and 4 stored results. About {load.max()/60:.0f} min per job, "
          f"{load.sum()/3600:.0f} CPU hours")


def pair(table, a, b):
    d = (table[a]-table[b]).round(10).to_numpy()
    low, high = np.percentile(np.random.default_rng(42).choice(d, (10000, len(d))).mean(1), [2.5, 97.5])
    return dict(model=a, reference=b, difference_pp=d.mean(), low_pp=low, high_pp=high, wins=int((d > 0).sum()),
                ties=int((d == 0).sum()), losses=int((d < 0).sum()), p=N.signed_rank(d))


def holm(rows):
    worst = 0.
    for i, r in enumerate(sorted(rows, key=lambda r: r["p"])):
        worst = r["holm_p"] = max(worst, min(1., r["p"]*(len(rows)-i)))
    return rows


def report():
    OUT.mkdir(exist_ok=True)
    new = pd.concat([pd.read_csv(p) for p in sorted(PARTS.glob("part-*.csv"))], ignore_index=True)
    new.sort_values(KEY).to_csv(OUT/"folds.csv", index=False)
    got = list(new[KEY].itertuples(index=False, name=None))
    missing = sorted(set(tasks())-set(got))
    pd.DataFrame(missing, columns=KEY).to_csv(OUT/"missing.csv", index=False)
    if missing or len(got) != 15120:
        sys.exit(f"{len(got)} folds, {len(missing)} missing. See missing.csv and re-run the failed jobs")
    last = pd.read_csv(LAST)
    assert len(last) == 7800 and not last.duplicated(N.KEY).any()
    old = pd.concat([N.saved(), last, refined().assign(model="Refined ensemble (r3)")], ignore_index=True)
    df = pd.concat([old.assign(draw=0), new], ignore_index=True)
    models = ENS+["Refined ensemble (r3)", "TabM", "SVM", "RF", "WedRVFL"]+[m+"-ext" for m in N.RVFLS]
    zero = df[(df.draw == 0) & df.model.isin(models)]
    assert not zero.duplicated(KEY).any() and zero.groupby("model").size().reindex(models).eq(840).all()

    # Draw 0, every method.
    where = {"clean": zero.label_noise == 0, **{f"label {v:.0%}": zero.label_noise == v for v in EX.NOISE_LEVELS},
             "label 30-40%": zero.label_noise.isin(HIGH)}
    per = pd.concat({c: zero[s].groupby(["dataset", "model"])[METRICS].mean()*100 for c, s in where.items()},
                    names=["condition"])
    per.to_csv(OUT/"datasets_draw0.csv")
    means = per.groupby(["condition", "model"]).mean()
    wide = means.accuracy.unstack("condition")[list(where)]
    for metric in ("f1_macro", "auc"):
        wide[metric+" 30-40%"] = means.loc["label 30-40%"][metric]
    wide = wide.sort_values("label 30-40%", ascending=False)
    others = [m for m in models if m not in ENS and not m.startswith("Refined")]
    rivals = []
    for c in ("clean", "label 30-40%"):
        table = per.loc[c].accuracy.unstack()
        assert table.shape == (14, len(models)) and not table.isna().any().any()
        rivals += [dict(condition=c, **r) for r in holm([pair(table, "Ens-RW", m) for m in others])]

    # All draws. Average folds, levels and draws within a dataset first.
    many = df[df.label_noise.isin(HIGH) & df.model.isin(ENS+SINGLE)]
    count = many.groupby(["dataset", "model"]).draw.nunique().unstack()
    assert count.shape == (14, 6) and all(count.loc[d].eq(draws(d)).all() for d in count.index)
    level = many.groupby(["dataset", "model"])[METRICS].mean()*100
    level.to_csv(OUT/"datasets_all_draws.csv")
    tests = []
    for metric in METRICS:
        table = level[metric].unstack()
        tests += [dict(metric=metric, role="primary", **pair(table, *PRIMARY), holm_p=np.nan)]
        tests += [dict(metric=metric, role="secondary", **r) for r in holm([pair(table, *p) for p in SECONDARY])]
    tests, rivals = pd.DataFrame(tests), pd.DataFrame(rivals)
    tests.to_csv(OUT/"tests.csv", index=False)
    rivals.to_csv(OUT/"rivals_draw0.csv", index=False)

    high = new[new.label_noise.isin(HIGH)]
    chosen = high.params.map(ast.literal_eval)
    picks = pd.DataFrame(dict(model=high.model, strongest=chosen.map(lambda p: p.get("lam") == max(N.STRONGER["lam"])
                                                                     or p.get("C") == min(N.STRONGER["C"])),
                              alpha_zero=chosen.map(lambda p: p.get("alpha") == 0.),
                              omega_one=chosen.map(lambda p: p.get("omega_r") == 1.)))
    picks = (picks.groupby("model").mean()*100).reset_index()
    picks.to_csv(OUT/"picks.csv", index=False)

    text = ["## Primary and secondary comparisons, 30-40% label noise, all draws",
            "The first row of each metric is the primary pair. The interval is a 95% bootstrap over datasets.",
            N.table_md(tests),
            "## Mean over 14 benchmarks, 30-40% label noise, all draws",
            N.table_md(level.groupby("model").mean().sort_values("accuracy", ascending=False).reset_index()),
            "## Mean accuracy (%), 14 benchmarks, draw 0", N.table_md(wide.reset_index()),
            "## Ens-RW against other methods, accuracy, draw 0", N.table_md(rivals),
            "## Accuracy by dataset, 30-40% label noise, all draws",
            N.table_md(level.accuracy.unstack()[ENS+SINGLE].reset_index())]
    for c, metric in [("label 30-40%", "accuracy"), ("clean", "accuracy"), ("label 30-40%", "f1_macro"),
                      ("label 30-40%", "auc")]:
        text += [f"## {metric} by dataset, {c}, draw 0", N.table_md(per.loc[c][metric].unstack()[models].reset_index())]
    text += ["## Share of folds at 30-40% noise that chose the strongest penalty, alpha = 0 or omega_r = 1 (%)",
             N.table_md(picks)]
    (OUT/"summary.md").write_text("\n\n".join(text)+"\n")
    print((OUT/"summary.md").read_text())


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "fit":
        fit(int(sys.argv[2]))
    else:
        report()
