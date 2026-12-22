"""Label noise on all 14 benchmarks. Run in the pinned upstream checkout with the r3 overlay.

Part 1, 3,600 folds. Eight methods at five label-noise levels on the nine benchmarks that the
earlier runs left out. Search spaces are the earlier ones. SVM and RF use the definitions from
upstream commit 21511f80, the last one that contained them.

Part 2, 4,200 folds. The five RVFL-family methods on all 14 benchmarks, clean and at the five
label-noise levels, with four stronger ridge penalties added to each search range (names end in
-ext). In the earlier runs at 30-40% label noise edRVFL chose its strongest available penalty in
55% of folds and RVFL in 45%, so those ranges stopped too early. The budget stays at 30 settings.

Folds, preprocessing, noise, seeds and inner selection are those of evaluate.run_outer.

Comparisons fixed before this run. Primary: RW-IFRVFL-ext against RVFL-ext, accuracy averaged over
30% and 40% label noise, 14 benchmarks, exact two-sided signed-rank test. All others are secondary
and Holm-adjusted. A pilot on the nine small benchmarks prompted part 2, so it is not independent.

python noise14.py check | fit SHARD | report
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import ast
import platform
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import datasets as D
import evaluate as E
import experiments as EX
import models as M
import revision_models as R
import rvfl_variants
import rw_ifrvfl

SHARDS, WORKERS = 60, 4
RVFLS = ["RVFL", "RW-IFRVFL", "edRVFL", "edRVFL-FIS-K", "edRVFL-FIS-C"]
OTHERS = ["SVM", "RF", "TabM"]
NINE = [d for d in D.BENCHMARK if d not in EX.NOISE_DATASETS]
STRONGER = {"lam": [10., 100., 1e3, 1e4], "C": [2.**e for e in (-18, -15, -12, -9)]}
KEY = ["experiment", "dataset", "model", "label_noise", "feat_noise", "fold"]
METRICS = ["accuracy", "f1_macro", "auc"]
PARTS, OUT = Path("noise14_parts"), Path("noise14_results")
ZIP, OLD = Path("../r3-code-results.zip"), Path("../old/results")

R.register()
M.REGISTRY["SVM"] = (lambda **p: SVC(kernel="rbf", **p),
                     {"C": [0.01, 0.1, 1, 10, 100, 1000], "gamma": ["scale", 1e-3, 1e-2, 0.1, 1, 10]})
M.REGISTRY["RF"] = (lambda **p: RandomForestClassifier(n_jobs=1, random_state=42, **p),
                    {"n_estimators": [100, 200, 500], "max_depth": [None, 5, 10, 20],
                     "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", "log2", 0.5]})
M.CAPPED["SVM"] = 20000
for _m in RVFLS:
    M.REGISTRY[_m+"-ext"] = M.REGISTRY[_m]
# Stop on any failed inner fit instead of scoring it as minus infinity.
M.PHASE1_MODELS += [m for m in RVFLS+OTHERS+[m+"-ext" for m in RVFLS] if m not in M.PHASE1_MODELS]
_configs = M.configs


def penalty(name):
    return "lam" if "lam" in M.REGISTRY[name][1] else "C"


def configs(name, n=30, seed=42):
    """For -ext, keep the original settings and cycle evenly through the longer penalty range."""
    if not name.endswith("-ext"):
        return _configs(name, n, seed)
    key, space = penalty(name), M.REGISTRY[name][1]
    values = list(space[key])+STRONGER[key]
    rng = np.random.default_rng(seed)
    order = [float(v) for _ in range(n) for v in rng.permutation(values)][:n]
    if name == "RVFL-ext":  # The original grid has only 25 settings.
        widths = {v: iter(rng.permutation(space["n_hidden"])) for v in values}
        return [dict(n_hidden=int(next(widths[v])), lam=v) for v in order]
    out = []
    for p in _configs(name, n, seed):  # Take the next value that does not repeat a setting.
        i = next(i for i, v in enumerate(order) if dict(p, **{key: v}) not in out)
        out.append(dict(p, **{key: order.pop(i)}))
    return out


M.configs = configs


def tasks():
    first = [("label_noise", d, m, ln, 0., f) for d in NINE for m in RVFLS+OTHERS
             for ln in EX.NOISE_LEVELS for f in range(10)]
    second = [("label_noise" if ln else "benchmark", d, m+"-ext", ln, 0., f) for d in D.BENCHMARK
              for m in RVFLS for ln in [0.]+EX.NOISE_LEVELS for f in range(10)]
    return first+second


# Mean seconds per clean fold in the earlier runs, in the order RVFLS+OTHERS. Used for placement only.
SECONDS = {
    "adult": (6, 30, 59, 55, 56, 109, 160, 753), "australian": (3, 5, 11, 11, 12, 5, 88, 120),
    "breast": (2, 2, 7, 6, 7, 3, 51, 54), "diabetes": (4, 20, 36, 42, 42, 138, 109, 495),
    "heart": (2, 2, 5, 7, 6, 2, 58, 58), "horse-colic": (3, 5, 7, 11, 11, 6, 85, 76),
    "ionosphere": (2, 2, 6, 6, 10, 2, 80, 66), "magic": (2, 6, 37, 37, 42, 52, 297, 519),
    "mammographic": (2, 3, 12, 11, 13, 9, 64, 180), "monk-2": (2, 2, 6, 7, 6, 2, 71, 88),
    "mushroom": (7, 12, 44, 53, 48, 117, 62, 576), "phoneme": (4, 6, 66, 55, 80, 84, 280, 1065),
    "pima": (2, 3, 9, 11, 11, 5, 81, 137), "wisconsin": (2, 2, 11, 10, 11, 3, 94, 101)}


def cost(t):
    name = t[2].removesuffix("-ext")
    slower = {"SVM": 2., "RF": 1.35}.get(name, 1.1) if t[3] else 1.
    return SECONDS[t[1]][(RVFLS+OTHERS).index(name)]*slower


def plan():
    bins, load = [[] for _ in range(SHARDS*WORKERS)], np.zeros(SHARDS*WORKERS)
    for t in sorted(tasks(), key=lambda t: (-cost(t), t)):
        j = int(load.argmin())
        bins[j].append(t)
        load[j] += cost(t)
    return bins, load


def run_slot(batch):
    rows, errors, last = [], [], None
    for t in batch:
        exp, ds, name, ln, fn, f = t
        start = time.perf_counter()
        try:
            if ds != last:
                assert Path("splits", ds+".npz").is_file(), ds
                X, y, _ = D.load(ds)
                last = ds
            rw_ifrvfl.clear_cache()
            rvfl_variants._D2_CACHE.clear()
            row, = E.run_outer(name, X, y, ds, label_noise=ln, feat_noise=fn, folds=[f])
            assert np.isfinite([row[k] for k in METRICS+["inner_f1"]]).all()
            rows.append(dict(row, experiment=exp, wall_s=time.perf_counter()-start,
                             host_cpu=platform.processor(), host_cores=os.cpu_count(),
                             host_os=platform.platform(), python=platform.python_version()))
        except Exception as e:
            errors.append(f"{t}: {e!r}")
        print(t, round(time.perf_counter()-start, 1), "s", flush=True)
    return rows, errors


def fit(shard):
    assert 0 <= shard < SHARDS
    batches = plan()[0][shard*WORKERS:(shard+1)*WORKERS]
    with ProcessPoolExecutor(WORKERS) as pool:
        done = list(pool.map(run_slot, batches))
    PARTS.mkdir(exist_ok=True)
    pd.DataFrame(sum([r for r, _ in done], [])).to_csv(PARTS/f"part-{shard:03d}.csv", index=False)
    errors = sum([e for _, e in done], [])
    if errors:
        sys.exit("\n".join(["Failed folds"]+errors))


def saved():
    """Earlier clean and label-noise folds of the eight methods."""
    with zipfile.ZipFile(ZIP) as z, z.open("r3-code-results/results/revision-results/all_folds.csv") as f:
        new = pd.read_csv(f)
    old = pd.concat([pd.read_csv(OLD/f"{e}_all.csv").assign(experiment=e)
                     for e in ("benchmark", "label_noise")])
    df = pd.concat([new[new.model.isin(RVFLS+["TabM"])], old[old.model.isin(["SVM", "RF"])]],
                   ignore_index=True)
    df = df[df.experiment.isin(["benchmark", "label_noise"])]
    assert len(df) == 8*(140+250) and not df.duplicated(KEY).any()
    return df


def check():
    todo = tasks()
    assert len(todo) == len(set(todo)) == 7800
    bins, load = plan()
    assert sorted(sum(bins, [])) == sorted(todo) and min(map(len, bins)) > 0
    for d in D.BENCHMARK:
        assert Path("splits", d+".npz").is_file(), d
    for m in RVFLS:
        new, key = M.configs(m+"-ext"), penalty(m)
        assert len(new) == len({repr(sorted(p.items())) for p in new}) == 30, m
        used = pd.Series([p[key] for p in new]).value_counts()
        assert set(used.index) == set(M.REGISTRY[m][1][key]) | set(STRONGER[key]), m
        assert used.max()-used.min() <= 1, m
    # One stored fold per method must come back exactly.
    before = saved().set_index(KEY)
    for ds, m, ln, f in [("heart", "RVFL", .4, 1), ("heart", "RW-IFRVFL", .3, 2), ("ionosphere", "edRVFL", .4, 3),
                         ("australian", "edRVFL-FIS-K", .3, 4), ("heart", "edRVFL-FIS-C", .4, 0),
                         ("ionosphere", "SVM", .4, 1), ("heart", "RF", .3, 0), ("heart", "TabM", .4, 3)]:
        (row,), errors = run_slot([("label_noise", ds, m, ln, 0., f)])
        ref = before.loc[("label_noise", ds, m, ln, 0., f)]
        assert not errors and ast.literal_eval(row["params"]) == ast.literal_eval(ref.params), (m, errors)
        np.testing.assert_allclose([row[k] for k in METRICS], ref[METRICS].astype(float), atol=1e-9, err_msg=m)
    print(f"Checked 7,800 folds and 8 stored results. About {load.max()/60:.0f} min per job, "
          f"{load.sum()/3600:.0f} CPU hours")


def signed_rank(d):
    """Exact two-sided signed-rank p value. Zeros are dropped and ties share ranks."""
    d = d[d != 0]
    ranks, null = rankdata(abs(d)), np.zeros(1)
    for r in ranks:
        null = np.concatenate([null+r, null-r])
    return float((abs(null) >= abs(np.sign(d)@ranks)-1e-9).mean())


def compare(means, ref, others, metric):
    rows = []
    for m in others:
        d = (means[ref]-means[m]).round(10).to_numpy()
        rows.append(dict(metric=metric, model=ref, reference=m, datasets=len(d), difference_pp=d.mean(),
                         wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                         p=signed_rank(d)))
    worst = 0.
    for i, r in enumerate(sorted(rows, key=lambda r: r["p"])):
        worst = r["holm_p"] = max(worst, min(1., r["p"]*(len(rows)-i)))
    return rows


def report():
    OUT.mkdir(exist_ok=True)
    df = pd.concat([pd.read_csv(p) for p in sorted(PARTS.glob("part-*.csv"))], ignore_index=True)
    df.sort_values(KEY).to_csv(OUT/"folds.csv", index=False)
    got = list(df[KEY].itertuples(index=False, name=None))
    missing = sorted(set(tasks())-set(got))
    pd.DataFrame(missing, columns=KEY).to_csv(OUT/"missing.csv", index=False)
    if missing or len(got) != 7800:
        sys.exit(f"{len(got)} folds, {len(missing)} missing. See missing.csv and re-run the failed jobs")
    full = pd.concat([saved(), df], ignore_index=True)
    models = RVFLS+OTHERS+[m+"-ext" for m in RVFLS]
    assert full.groupby("model").size().eq(840).all() and set(full.model) == set(models)
    conditions = {"clean": full.label_noise == 0, **{f"label {v:.0%}": full.label_noise == v for v in EX.NOISE_LEVELS},
                  "label 30-40%": full.label_noise >= .3}
    per = pd.concat({c: full[s].groupby(["dataset", "model"])[METRICS].mean()*100 for c, s in conditions.items()},
                    names=["condition"])
    per.to_csv(OUT/"datasets.csv")
    means = per.groupby(["condition", "model"]).mean()
    means.to_csv(OUT/"means.csv")
    tests = []
    for c in ("clean", "label 30-40%"):
        for metric in METRICS:
            table = per.loc[c][metric].unstack()
            assert table.shape == (14, 13) and not table.isna().any().any()
            for ref, others in [("RW-IFRVFL-ext", [m+"-ext" for m in RVFLS if m != "RW-IFRVFL"]+OTHERS),
                                ("RW-IFRVFL", [m for m in RVFLS if m != "RW-IFRVFL"]+OTHERS)]:
                tests += [dict(condition=c, **r) for r in compare(table, ref, others, metric)]
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT/"tests.csv", index=False)
    # How often tuning still stops at the strongest penalty on offer.
    edge = []
    for m in models:
        name = m.removesuffix("-ext")
        if name not in RVFLS:
            continue
        key = penalty(name)
        values = M.REGISTRY[name][1][key]+(STRONGER[key] if m != name else [])
        strongest = max(values) if key == "lam" else min(values)
        g = full[full.model == m]
        hit = g.params.map(lambda p: ast.literal_eval(p)[key] == strongest)
        edge.append(dict(model=m, strongest=strongest, clean_pct=100*hit[g.label_noise == 0].mean(),
                         high_noise_pct=100*hit[g.label_noise >= .3].mean()))
    pd.DataFrame(edge).to_csv(OUT/"edge.csv", index=False)
    wide = means.accuracy.unstack("condition")[list(conditions)].sort_values("label 30-40%", ascending=False)
    main = tests[(tests.condition == "label 30-40%") & (tests.metric == "accuracy")]
    text = ["## Mean accuracy (%), 14 benchmarks", table_md(wide.reset_index()),
            "## RW-IFRVFL against each method, accuracy at 30-40% label noise",
            "The first row is the primary comparison. Its unadjusted p value applies.",
            table_md(main.drop(columns=["condition", "metric"])),
            "## Folds that chose the strongest penalty (%)", table_md(pd.DataFrame(edge))]
    (OUT/"summary.md").write_text("\n\n".join(text)+"\n")
    print((OUT/"summary.md").read_text())


def table_md(df):
    show = lambda v: f"{v:.4g}" if isinstance(v, float) and abs(v) < .1 else f"{v:.2f}" if isinstance(v, float) else str(v)
    return "\n".join(["| "+" | ".join(map(str, df.columns))+" |", "|"+" --- |"*df.shape[1]]
                     + ["| "+" | ".join(map(show, r))+" |" for r in df.itertuples(index=False)])


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "fit":
        fit(int(sys.argv[2]))
    else:
        report()
