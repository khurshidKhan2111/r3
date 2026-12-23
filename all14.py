"""Every method on every benchmark. Run in the pinned upstream checkout with the r3 overlay.

14 benchmarks clean, at five label-noise and at five feature-noise levels, plus the case study. Folds,
preprocessing, noise, seeds and inner selection are those of evaluate.run_outer. Four stages, in order:

  1  The ensemble test of ensemble14.py with its repeated draws, on clean and label-noise data.
  2  All other RVFL-type methods with longer penalty ranges (-ext), the three supplied prototypes as
     written (-orig), and feature noise and the case study for the methods of stage 1.
  3  TabM, RF, CatBoost, SVM, MLP-GCE, TRKM, XGBoost, LightGBM, KNN and NB on the nine benchmarks that
     had no noise results. Their clean, case-study and five-benchmark noise folds are archived.
  4  ANFIS and GBTSVM on the same nine benchmarks. They take 40% of the total time.

-ext keeps the earlier 30 settings of a method and cycles the ridge penalty evenly through its old
range and four stronger values, as in noise14.py. The -orig prototypes weight samples by
(1 + mu - nu) / 2, which is the current score at alpha = 0.5, so they never change a label. Their
Gaussian spread is scaled by the distance between the two class centres.

The comparisons fixed in ensemble14.py stay the primary and secondary ones. All others are
descriptive, with Holm adjustment within each table.

python all14.py check | fit STAGE SHARD | report STAGE
"""
import ensemble14 as A  # Imports noise14 first, which sets the thread limits.
import noise14 as N
import ast
import functools
import importlib
import io
import os
import platform
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
import datasets as D
import evaluate as E
import experiments as EX
import focus_models as F
import models as M
import rvfl_variants
import rw_ifrvfl

WORKERS = 4
SHARDS = {1: 60, 2: 120, 3: 120, 4: 80}
FIRST = A.ENS+["WedRVFL"]+A.SINGLE
EXTEND = ["IFRVFLC", "NF-RVFL", "edRVFL", "edRVFL-FIS-K", "edRVFL-FIS-C", "IF-edRVFL-repro", "kNN-RVFL",
          "edRWIFRVFL-AE", "edRWIFRVFL-CNN1D", "RW-fine", "RW-keep-target", "RW-unscaled"]
PROTOTYPES = {"Ensemble-RWIFRVFL": ("Ensemble_RWIFRVFL", "EnsembleRWIFRVFL",
                                    dict(n_estimators=10, n_jobs=1, k_values=(3, 9, 25, 50))),
              "edRWIFRVFL-AE": ("edRWIFRVFL_AE", "AEEnsembleRWIFRVFL", {}),
              "edRWIFRVFL-CNN1D": ("edRWIFRVFL_CNN1D", "CNNEnsembleRWIFRVFL", dict(batch_size=256))}
SECOND = [m+"-ext" for m in EXTEND]+[m+"-orig" for m in PROTOTYPES]
THIRD = ["TabM", "RF", "CatBoost", "SVM", "MLP-GCE", "TRKM", "XGBoost", "LightGBM", "KNN", "NB"]
FOURTH = ["ANFIS", "GBTSVM"]
KEY = ["experiment", "dataset", "model", "label_noise", "feat_noise", "draw", "fold"]
METRICS = N.METRICS
NEED = {"benchmark": 140, "label_noise": 700, "feature_noise": 700, "case_study": 10}
PARTS, OUT = Path("all14_parts"), Path("all14_results")


def penalty(name):
    return next(k for k in ("lam", "reg", "C") if k in M.REGISTRY[name][1])


def longer(name):
    key = penalty(name)
    values = list(M.REGISTRY[name][1][key])+N.STRONGER["C" if key == "C" else "lam"]
    rng = np.random.default_rng(42)
    order = [float(v) for _ in range(30) for v in rng.permutation(values)][:30]
    out = []
    for p in A.configs(name):
        i = next(i for i, v in enumerate(order) if dict(p, **{key: v}) not in out)
        out.append(dict(p, **{key: order.pop(i)}))
    return out


def prototype(name):
    module, cls, fixed = PROTOTYPES[name]
    folder = str(N.ZIP/"r3-code-results"/"initial-prototypes")  # Python imports straight from the archive.
    if folder not in sys.path:
        sys.path.append(folder)
    build = getattr(importlib.import_module(module), cls)
    return lambda **p: build(random_state=42, **fixed, **p)


for _m in EXTEND:
    M.REGISTRY[_m+"-ext"] = M.REGISTRY[_m]
for _m in PROTOTYPES:
    M.REGISTRY[_m+"-orig"] = (prototype(_m), {})
# Stop on failed inner fits of these models. The upstream baselines keep their original handling.
M.PHASE1_MODELS += [m for m in SECOND if m not in M.PHASE1_MODELS]


@functools.lru_cache(None)
def settings(name):
    base = name.removesuffix("-ext").removesuffix("-orig")
    if name.endswith("-orig"):
        if base == "Ensemble-RWIFRVFL":
            return A.configs("Ens-RVFL")
        return [{k: v for k, v in p.items() if k != "alpha"} for p in longer(base)]
    return longer(base) if name in SECOND else A.configs(name)


M.configs = lambda name, n=30, seed=42: settings(name)

CLEAN = [("benchmark", 0., 0.)]
LABEL = [("label_noise", v, 0.) for v in EX.NOISE_LEVELS]
FEATURE = [("feature_noise", 0., v) for v in EX.NOISE_LEVELS]


def grid(models, datasets, conditions):
    return [(e, d, m, ln, fn, 0, f) for d in datasets for m in models for e, ln, fn in conditions for f in range(10)]


def tasks(stage):
    if stage == 1:
        first = [("label_noise" if ln else "benchmark", d, m, ln, 0., r, f) for d, m, ln, r, f in A.tasks()]
        return first+grid(A.SINGLE, D.BENCHMARK, CLEAN+LABEL)
    if stage == 2:
        return (grid(SECOND, D.BENCHMARK, CLEAN+LABEL+FEATURE)+grid(FIRST, D.BENCHMARK, FEATURE)
                + grid(SECOND+FIRST, D.CASE_STUDIES, [("case_study", 0., 0.)]))
    return grid(THIRD if stage == 3 else FOURTH, N.NINE, LABEL+FEATURE)


@functools.lru_cache(None)
def archive(member):
    with zipfile.ZipFile(N.ZIP) as z:
        return pd.read_csv(io.BytesIO(z.read("r3-code-results/results/"+member)))


@functools.lru_cache(None)
def seconds():
    """Mean clean time per model and dataset in the earlier runs, and its growth under noise."""
    df = archive("revision-results/all_folds.csv")
    df = df.assign(s=df.tune_s+df.fit_s+df.predict_s)
    clean = df[df.experiment.isin(["benchmark", "case_study"])]
    five = df[df.dataset.isin(EX.NOISE_DATASETS)]
    noisy = five[five.experiment != "benchmark"].groupby(["model", "experiment", "label_noise", "feat_noise"]).s.mean()
    growth = noisy.div(five[five.experiment == "benchmark"].groupby("model").s.mean(), level="model")
    return clean.groupby(["model", "dataset"]).s.mean().to_dict(), growth.to_dict()


def cost(t):
    exp, ds, m, ln, fn, *_ = t
    if m in ("SVM", "RF"):
        return N.cost(("label_noise", ds, m, .3, 0., 0))
    base = {"WedRVFL": "edRVFL", **{e: "Ensemble-RWIFRVFL" for e in A.ENS}}.get(
        m, m.removesuffix("-ext").removesuffix("-orig"))
    clean, growth = seconds()
    return 1.05*clean[base, ds]*growth.get((base, exp, ln, fn), 1.)


def spread(todo, slots):
    bins, load = [[] for _ in range(slots)], np.zeros(slots)
    for t in sorted(todo, key=lambda t: (-cost(t), t)):
        j = int(load.argmin())
        bins[j].append(t)
        load[j] += cost(t)
    return bins, load


def run_task(t, X, y):
    exp, ds, name, ln, fn, draw, f = t
    if draw:
        return dict(A.run_fold((ds, name, ln, draw, f), X, y), experiment=exp, feat_noise=fn)
    A.INIT[0] = 42
    rw_ifrvfl.clear_cache()
    rvfl_variants._D2_CACHE.clear()
    F._vote_cache.clear()
    row, = E.run_outer(name, X, y, ds, label_noise=ln, feat_noise=fn, folds=[f])
    return dict(row, experiment=exp, draw=0)


@functools.lru_cache(1)
def load(dataset):
    assert Path("splits", dataset+".npz").is_file(), dataset
    return D.load(dataset)[:2]


def run_one(t):
    start = time.perf_counter()
    try:
        row = run_task(t, *load(t[1]))
        assert np.isfinite([row[k] for k in METRICS+["inner_f1"]]).all(), "score is not finite"
        row = dict(row, wall_s=time.perf_counter()-start, host_cpu=platform.processor(), host_cores=os.cpu_count(),
                   host_os=platform.platform(), python=platform.python_version())
    except Exception as e:
        row = None
        print(f"::warning::Failed fold {t}: {e!r}", flush=True)
    print(*t, round(time.perf_counter()-start, 1), "s", flush=True)
    return row


def run(todo, path, hours=5.):
    """Longest folds first on four processes. Keep what is done if time runs out or a process dies."""
    rows, pool = [], ProcessPoolExecutor(WORKERS)
    jobs = [pool.submit(run_one, t) for t in sorted(todo, key=lambda t: (-cost(t), t))]
    try:
        for job in as_completed(jobs, timeout=3600*hours):
            rows.append(job.result())
    except (TimeoutError, BrokenProcessPool) as e:
        print(f"::warning::Stopped early: {e!r}", flush=True)
        for process in list((pool._processes or {}).values()):
            process.kill()
    pool.shutdown(cancel_futures=True)
    rows = [r for r in rows if r]
    PARTS.mkdir(exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)
    print(f"{len(rows)} of {len(todo)} folds finished", flush=True)
    return rows


def fit(stage, shard):
    bins = spread(tasks(stage), SHARDS[stage]*WORKERS)[0]
    run(sum(bins[shard*WORKERS:(shard+1)*WORKERS], []), PARTS/f"part-{stage}-{shard:03d}.csv")


def stored():
    """Archived folds: 650 for each baseline of stages 3 and 4, and the three follow-ups of the earlier run."""
    df = archive("revision-results/all_folds.csv")
    old = pd.concat([pd.read_csv(N.OLD/f"{e}_all.csv").assign(experiment=e) for e in NEED], ignore_index=True)
    df = pd.concat([df[df.model.isin(THIRD+FOURTH)], old[old.model.isin(["SVM", "RF"])]], ignore_index=True)
    assert df.groupby("model").size().reindex(THIRD+FOURTH).eq(650).all()
    three = archive("focus-14-results/all_folds.csv")
    three = three[three.seed == 42]
    three = three.assign(model=three.model.map({F.FINE: "Refined ensemble (r3)", F.CONS: "Consensus ensemble (r3)",
                                                F.DEEP: "Weighted-edRWIFRVFL (r3)"}))
    return pd.concat([df, three], ignore_index=True)[[k for k in KEY if k != "draw"]+METRICS].assign(draw=0)


def check():
    size = {1: 16800, 2: 28220, 3: 9000, 4: 1800}
    every = sum([tasks(s) for s in SHARDS], [])
    assert {s: len(tasks(s)) for s in SHARDS} == size and len(set(every)) == len(every) == 55820
    for d in D.BENCHMARK+D.CASE_STUDIES:
        assert Path("splits", d+".npz").is_file(), d
    for m in SECOND:
        found, count = M.configs(m), 24 if m == "Ensemble-RWIFRVFL-orig" else 30
        assert len(found) == len({repr(sorted(p.items())) for p in found}) == count, m
        used = pd.Series([p[penalty(m.removesuffix("-ext").removesuffix("-orig"))] for p in found]).value_counts()
        assert used.max()-used.min() <= 1, m
    for m in ("edRVFL", "edRVFL-FIS-K", "edRVFL-FIS-C"):
        assert M.configs(m+"-ext") == N.configs(m+"-ext"), m
    stored()
    # Archived and new folds end up in the same tables, so archived ones must be reproducible here.
    old = pd.concat([archive("revision-results/all_folds.csv"), pd.concat([pd.read_csv(
        N.OLD/f"{e}_all.csv").assign(experiment=e) for e in NEED]).query("model in ['SVM', 'RF']")], ignore_index=True)
    again = [("label_noise", "heart", m, .3, 0., 0, 1) for m in THIRD+FOURTH+EXTEND+["Ensemble-RWIFRVFL"]]
    fresh = [("feature_noise", "heart", m, 0., .2, 0, 0) for m in FIRST+SECOND]
    rows = pd.DataFrame(run(again+fresh, PARTS/"check.csv"))
    assert len(rows) == len(again)+len(fresh), "A model failed. See the warnings above"
    a = rows[rows.experiment == "label_noise"].merge(old, on=[k for k in KEY if k != "draw"], suffixes=("", "_old"))
    a["same"] = [ast.literal_eval(p) == ast.literal_eval(q) for p, q in zip(a.params, a.params_old)]
    a["gap"] = (a.accuracy-a.accuracy_old).abs()
    print(a[["model", "accuracy", "accuracy_old", "same"]].to_string(index=False))
    assert len(a) == len(again)
    family = a[a.model.isin(EXTEND+["Ensemble-RWIFRVFL"])]
    assert family.same.all() and family.gap.max() < 1e-9, "An RVFL-type method does not reproduce"
    # Other libraries may round differently on another processor.
    assert a.gap.mean() < .02, "The baselines do not reproduce"
    for s in SHARDS:
        load = spread(tasks(s), SHARDS[s]*WORKERS)[1]
        print(f"Stage {s}: {size[s]} folds, {SHARDS[s]} jobs of about {load.max()/60:.0f} min, {load.sum()/3600:.0f} CPU h")


def md(df, digits=2):
    show = lambda v: "" if isinstance(v, float) and np.isnan(v) else f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    return "\n".join(["| "+" | ".join(map(str, df.columns))+" |", "|"+" --- |"*df.shape[1]]
                     + ["| "+" | ".join(map(show, r))+" |" for r in df.itertuples(index=False)])


def report(stage):
    PARTS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    read = lambda: pd.concat([pd.read_csv(p) for p in sorted(PARTS.glob("part-*.csv"))], ignore_index=True)
    new = read()
    want = set(tasks(stage))
    lost = sorted(want-set(new[KEY].itertuples(index=False, name=None)))
    hours = sum(map(cost, lost))/3600/WORKERS
    print(f"Stage {stage}: {len(want)-len(lost)} of {len(want)} folds arrived")
    if lost and hours < 4:  # A job that broke is made up for here.
        run(lost, PARTS/f"part-{stage}-repair.csv")
        new = read()
        lost = sorted(want-set(new[KEY].itertuples(index=False, name=None)))
    assert not new.duplicated(KEY).any()
    new.to_csv(OUT/"new_folds.csv", index=False)
    pd.DataFrame(lost, columns=KEY).to_csv(OUT/"missing.csv", index=False)
    text = [f"# Results after stage {stage} of 4", f"Missing folds in this stage: {len(lost)}"]

    # Stage 1 comparisons, on all draws.
    high = new[(new.experiment == "label_noise") & new.label_noise.isin(A.HIGH)]
    many = high[high.model.isin(A.ENS+A.SINGLE)]
    if len(many) == sum(A.draws(d)*20*6 for d in D.BENCHMARK):
        level = many.groupby(["dataset", "model"])[METRICS].mean()*100
        tests = []
        for metric in METRICS:
            t = level[metric].unstack()
            tests += [dict(metric=metric, role="primary", **A.pair(t, *A.PRIMARY), holm_p=np.nan)]
            tests += [dict(metric=metric, role="secondary", **r) for r in A.holm([A.pair(t, *p) for p in A.SECONDARY])]
        pd.DataFrame(tests).to_csv(OUT/"ensemble_tests.csv", index=False)
        level.to_csv(OUT/"ensemble_datasets.csv")
        text += ["## Ensemble test, 30-40% label noise, all draws",
                 "The first row of each metric is the primary pair. The interval is a 95% bootstrap over datasets.",
                 md(pd.DataFrame(tests), 4),
                 "### Accuracy by dataset, all draws", md(level.accuracy.unstack()[A.ENS+A.SINGLE].reset_index())]

    # Every method with complete folds, draw 0.
    df = pd.concat([stored(), new[new.draw == 0][KEY+METRICS]], ignore_index=True)
    assert not df.duplicated(KEY).any()
    count = df.groupby(["model", "experiment"]).size().unstack(fill_value=0).reindex(columns=list(NEED), fill_value=0)
    part = count[count.ne(pd.Series(NEED)).any(axis=1)]
    text += ["## Methods without complete folds yet", md(part.reset_index()) if len(part) else "None"]
    where = {"clean": df.experiment == "benchmark"}
    for e, col, tag in (("label_noise", "label_noise", "label"), ("feature_noise", "feat_noise", "feature")):
        where |= {f"{tag} {v:.0%}": (df.experiment == e) & (df[col] == v) for v in EX.NOISE_LEVELS}
        where |= {f"{tag} mean": df.experiment == e, f"{tag} 30-40%": (df.experiment == e) & df[col].isin(A.HIGH)}
    where["case study"] = df.experiment == "case_study"
    whole = {e: set(count.index[count[e] == n]) for e, n in NEED.items()}
    per = {}
    for c, s in where.items():
        g = df[s]
        g = g[g.model.isin(whole[g.experiment.iloc[0]])]
        per[c] = g.groupby(["dataset", "model"])[METRICS].mean()*100
    per = pd.concat(per, names=["condition"])
    per.to_csv(OUT/"datasets.csv")
    means = per.groupby(["condition", "model"]).mean()
    for metric in METRICS:
        t = means[metric].unstack("condition")[list(where)].sort_values("label 30-40%", ascending=False)
        t.to_csv(OUT/f"means_{metric}.csv")
        text += [f"## Mean {metric} (%), 14 benchmarks, draw 0", md(t.reset_index())]
    main = ["clean", "label mean", "label 30-40%", "feature mean"]
    ranks, rivals = {}, []
    for c in main:
        for metric in METRICS:
            t = per.loc[c][metric].unstack()
            assert len(t) == 14 and not t.isna().any().any()
            if metric == "accuracy":
                p = friedmanchisquare(*[t[m] for m in t]).pvalue
                ranks[f"{c} (Friedman p {p:.1e})"] = t.rank(axis=1, ascending=False).mean()
            for focal in ("Ens-RW", "RW-IFRVFL-ext"):
                if focal in t:
                    rivals += [dict(condition=c, metric=metric, **r)
                               for r in A.holm([A.pair(t, focal, m) for m in t if m != focal])]
    ranks = pd.DataFrame(ranks)
    ranks.to_csv(OUT/"ranks.csv")
    text += ["## Mean accuracy rank (1 is best)", md(ranks.sort_values(ranks.columns[2]).reset_index(names="model"))]
    if rivals:
        rivals = pd.DataFrame(rivals)
        rivals.to_csv(OUT/"rivals.csv", index=False)
        for focal, g in rivals[rivals.metric == "accuracy"].groupby("model"):
            text += [f"## {focal} against every other method, accuracy, draw 0",
                     md(g.drop(columns=["metric", "model"]).sort_values(["condition", "difference_pp"]), 4)]
    for c in main:
        t = per.loc[c].accuracy.unstack().T
        text += [f"## Accuracy by dataset, {c}, draw 0", md(t.loc[t.mean(axis=1).sort_values(ascending=False).index]
                                                           .reset_index())]
    # How often tuning stops at the strongest penalty or switches the weighting off.
    picks = []
    for m, g in new[new.draw == 0].groupby("model"):
        found = settings(m)
        key = next((k for k in ("lam", "reg", "C") if k in found[0] and m not in THIRD+FOURTH), None)
        if key:
            best = (min if key == "C" else max)(p[key] for p in found)
            chosen = g.params.map(ast.literal_eval)
            for tag, s in (("clean", g.experiment == "benchmark"), ("label 30-40%", g.label_noise.isin(A.HIGH))):
                if s.any():
                    picks.append(dict(model=m, condition=tag, strongest_pct=100*chosen[s].map(lambda p: p[key] == best).mean(),
                                      alpha_zero_pct=100*chosen[s].map(lambda p: p.get("alpha") == 0.).mean()))
    picks = pd.DataFrame(picks)
    picks.to_csv(OUT/"picks.csv", index=False)
    text += ["## Share of folds that chose the strongest penalty or alpha = 0", md(picks)]
    (OUT/"summary.md").write_text("\n\n".join(text)+"\n")
    print((OUT/"summary.md").read_text())
    # Ten-fold means and deviations of every setting, for the paper's tables.
    cells = df[df.model.isin(set.union(*whole.values()))].groupby(KEY[:5])[METRICS].agg(["mean", "std"])*100
    cells.columns = ["_".join(c) for c in cells.columns]
    cells.to_csv(OUT/"settings.csv")
    print("BEGIN SETTINGS")
    print(cells.round(3).to_csv())
    print("END SETTINGS")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "fit":
        fit(int(sys.argv[2]), int(sys.argv[3]))
    else:
        report(int(sys.argv[2]))
