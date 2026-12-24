"""The last controls for the paper. Run in the pinned upstream checkout with the r3 overlay.

  1  The five RVFL-type methods of noise14.py with their original penalty ranges under label noise, on
     the nine benchmarks whose fold results were lost. The other five benchmarks are archived.
  2  The autoencoder and CNN variants with the weighting off (-off), which is alpha = 0 in the same 30
     settings, on clean data, label noise, feature noise and the case study.
  3  Repeated noise draws at 30% and 40% for both variants, on and off, and for the methods that Ens-RW
     is compared with: 10 draws on the nine small benchmarks and 3 on the five large ones. STORED holds
     the finished all-draw accuracy of Ens-RW, Ens-RVFL and RVFL-ext from stage 1 of all14.py.

Comparisons fixed before this run, on accuracy averaged over 30% and 40% label noise and over draws, 14
benchmarks, exact two-sided signed-rank test. Families A and B are Holm-adjusted separately.
  A  Weighting on against off, in the autoencoder variant and in the CNN variant.
  B  Ens-RW against RVFL-ext and the five methods in RIVALS. Its first draw was seen before this run.
Family C repeats B for Ens-RVFL, the ensemble without weighting, and is descriptive.

python final14.py check | fit SHARD | report
"""
import all14 as Z  # Sets the thread limits and registers the earlier methods first.
import ensemble14 as A
import noise14 as N
import ast
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import datasets as D
import evaluate as E
import experiments as EX
import models as M
import rvfl_variants
from edrvfl import EnsembleDeepRVFL
from extensions import AEEnsembleRWIFRVFL, CNNEnsembleRWIFRVFL

SHARDS = 100
VARIANTS = ["edRWIFRVFL-AE", "edRWIFRVFL-CNN1D"]
OFF = [m+"-off" for m in VARIANTS]
RIVALS = ["edRVFL-ext", "edRVFL-FIS-K-ext", "edRVFL-FIS-C-ext", "WedRVFL", "IFRVFLC-ext"]
DRAWN = [m+"-ext" for m in VARIANTS]+OFF+RIVALS
HIGH = [("label_noise", v, 0.) for v in A.HIGH]
Z.PARTS, OUT = Path("final14_parts"), Path("final14_results")
# Accuracy (%) of Ens-RW, Ens-RVFL and RVFL-ext, https://github.com/khurshidKhan2111/r3/actions/runs/51303650325
STORED = {
    "adult": (82.67, 83.34, 82.41), "australian": (82.48, 82.00, 81.59), "breast": (59.89, 58.41, 57.00),
    "diabetes": (73.85, 74.19, 74.28), "heart": (72.83, 73.13, 71.74), "horse-colic": (70.76, 68.91, 68.67),
    "ionosphere": (76.55, 77.22, 74.65), "magic": (84.03, 84.10, 84.25), "mammographic": (79.78, 80.27, 79.27),
    "monk-2": (77.88, 79.41, 75.51), "mushroom": (99.32, 98.75, 98.40), "phoneme": (76.68, 77.36, 79.23),
    "pima": (71.66, 71.60, 70.65), "wisconsin": (90.64, 88.76, 87.74)}


def seeded(build, **fixed):
    return lambda **p: build(random_state=A.INIT[0], **fixed, **p)


BUILD = {"edRWIFRVFL-AE": seeded(AEEnsembleRWIFRVFL),
         "edRWIFRVFL-CNN1D": seeded(CNNEnsembleRWIFRVFL, batch_size=256),
         "edRVFL": seeded(EnsembleDeepRVFL),
         "edRVFL-FIS-K": seeded(EnsembleDeepRVFL, fis="K"),
         "edRVFL-FIS-C": seeded(EnsembleDeepRVFL, fis="C"),
         "IFRVFLC": seeded(rvfl_variants.FuzzyRVFL, variant="ifrvflc")}
for _m, _build in BUILD.items():
    M.REGISTRY[_m+"-ext"] = (_build, M.REGISTRY[_m][1])
for _m in VARIANTS:
    M.REGISTRY[_m+"-off"] = (BUILD[_m], {})
    M.PHASE1_MODELS.append(_m+"-off")


def configs(name, n=30, seed=42):
    if name in OFF:
        return [dict(p, alpha=0.) for p in Z.settings(name.removesuffix("-off")+"-ext")]
    return Z.settings(name)


M.configs = configs
_cost = Z.cost
Z.cost = lambda t: _cost((*t[:2], t[2].replace("-off", "-ext"), *t[3:]))


def tasks():
    more = [("label_noise", d, m, ln, 0., r, f) for d in D.BENCHMARK for m in DRAWN for ln in A.HIGH
            for r in range(1, A.draws(d)) for f in range(10)]
    return (Z.grid(N.RVFLS, N.NINE, Z.LABEL) + Z.grid(OFF, D.BENCHMARK, Z.CLEAN+Z.LABEL+Z.FEATURE)
            + Z.grid(OFF, D.CASE_STUDIES, [("case_study", 0., 0.)])
            + Z.grid([m for m in DRAWN if m not in OFF]+A.SINGLE, D.BENCHMARK, HIGH) + more)


def fit(shard):
    bins = Z.spread(tasks(), SHARDS*Z.WORKERS)[0]
    Z.run(sum(bins[shard*Z.WORKERS:(shard+1)*Z.WORKERS], []), Z.PARTS/f"part-{shard:03d}.csv")


def check():
    todo = tasks()
    assert len(todo) == len(set(todo)) == 24250
    for m in OFF:
        found = M.configs(m)
        assert len({repr(sorted(p.items())) for p in found}) == 30 and all(p["alpha"] == 0 for p in found), m
    X, y, _ = D.load("heart")
    X = D.make_preprocessor(X).fit_transform(X)
    y = E.flip_labels(y, .3, 1)
    A.INIT[0] = 42
    for m in BUILD:  # The seeded versions must equal the earlier ones for draw 0.
        p = M.configs(m+"-ext")[1]
        one, two = (M.build(k, **p).fit(X[:200], y[:200]) for k in (m, m+"-ext"))
        np.testing.assert_array_equal(E.scores_of(one, X[200:]), E.scores_of(two, X[200:]), err_msg=m)
    again = [("label_noise", "heart", m, .4, 0., 0, 1) for m in N.RVFLS]
    fresh = [("label_noise", "heart", m, .4, 0., 1, 0) for m in DRAWN]+[("feature_noise", "heart", m, 0., .2, 0, 0) for m in OFF]
    rows = pd.DataFrame(Z.run(again+fresh, Z.PARTS/"check.csv"))
    assert len(rows) == len(again)+len(fresh), "A model failed. See the warnings above"
    old = Z.archive("revision-results/all_folds.csv")
    a = rows[rows.draw == 0].merge(old, on=[k for k in Z.KEY if k != "draw"], suffixes=("", "_old"))
    assert len(a) == len(again) and (a.accuracy-a.accuracy_old).abs().max() < 1e-9
    load = Z.spread(todo, SHARDS*Z.WORKERS)[1]
    print(f"Checked 24,250 folds. About {load.max()/60:.0f} min per job, {load.sum()/3600:.0f} CPU hours")


def report():
    Z.PARTS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    read = lambda: pd.concat([pd.read_csv(p) for p in sorted(Z.PARTS.glob("part-*.csv"))], ignore_index=True)
    new, want = read(), set(tasks())
    lost = sorted(want-set(new[Z.KEY].itertuples(index=False, name=None)))
    print(f"{len(want)-len(lost)} of {len(want)} folds arrived")
    if lost and sum(map(Z.cost, lost))/3600/Z.WORKERS < 4:  # A job that broke is made up for here.
        Z.run(lost, Z.PARTS/"part-repair.csv")
        new = read()
        lost = sorted(want-set(new[Z.KEY].itertuples(index=False, name=None)))
    assert not new.duplicated(Z.KEY).any()
    new.to_csv(OUT/"folds.csv", index=False)
    if lost:
        sys.exit(f"{len(lost)} folds are missing, for example {lost[:3]}")
    text = ["# Last controls"]

    # Families A to C, all draws.
    high = new[(new.experiment == "label_noise") & new.label_noise.isin(A.HIGH)]
    many = high[high.model.isin(DRAWN)]
    count = many.groupby(["dataset", "model"]).size().unstack()
    assert all(count.loc[d].eq(20*A.draws(d)).all() for d in D.BENCHMARK)
    level = many.groupby(["dataset", "model"])[Z.METRICS].mean()*100
    level.to_csv(OUT/"all_draws.csv")
    acc = level.accuracy.unstack().join(pd.DataFrame(STORED, index=["Ens-RW", "Ens-RVFL", "RVFL-ext"]).T)
    pairs = {"A": [(m+"-ext", m+"-off") for m in VARIANTS], "B": [("Ens-RW", m) for m in ["RVFL-ext"]+RIVALS],
             "C": [("Ens-RVFL", m) for m in ["RVFL-ext"]+RIVALS],
             "Variants against one RVFL": [(m, "RVFL-ext") for m in [v+s for v in VARIANTS for s in ("-ext", "-off")]]}
    tests = pd.DataFrame([dict(family=f, **r) for f, ps in pairs.items() for r in A.holm([A.pair(acc, *p) for p in ps])])
    tests.to_csv(OUT/"tests.csv", index=False)
    text += ["## Comparisons at 30-40% label noise, all draws, accuracy", Z.md(tests, 4),
             "## Accuracy by dataset, 30-40% label noise, all draws", Z.md(acc.reset_index(names="dataset"))]

    # Figure 1. The lead of RW-IFRVFL with the original and with the longer penalty ranges, draw 0.
    old = Z.archive("revision-results/all_folds.csv")
    old = old[old.model.isin(N.RVFLS) & (old.experiment == "label_noise")]
    narrow = pd.concat([old, new[new.model.isin(N.RVFLS)]], ignore_index=True)
    assert len(narrow) == 5*14*50
    lead = []
    for tag, g, end in (("original", narrow[narrow.label_noise.isin(A.HIGH)], ""), ("longer", high[high.draw == 0], "-ext")):
        t = g[g.model.isin([m+end for m in N.RVFLS])].groupby(["dataset", "model"]).accuracy.mean().unstack()*100
        assert t.shape == (14, 5)
        lead += [dict(penalties=tag, **A.pair(t, "RW-IFRVFL"+end, m+end)) for m in N.RVFLS if m != "RW-IFRVFL"]
    lead = pd.DataFrame(lead)
    lead.to_csv(OUT/"figure1.csv", index=False)
    text += ["## Lead of RW-IFRVFL at 30-40% label noise by penalty range, draw 0", Z.md(lead, 4)]
    edge = []
    for m, g in narrow[narrow.label_noise.isin(A.HIGH)].groupby("model"):
        key = N.penalty(m)
        best = (max if key == "lam" else min)(M.REGISTRY[m][1][key])
        edge.append(dict(model=m, strongest_pct=100*g.params.map(lambda p: ast.literal_eval(p)[key] == best).mean()))
    text += ["## Folds at 30-40% noise that chose the strongest original penalty (%)", Z.md(pd.DataFrame(edge))]
    (OUT/"summary.md").write_text("\n\n".join(text)+"\n")
    print((OUT/"summary.md").read_text())
    cells = new[new.draw == 0].groupby(Z.KEY[:5])[Z.METRICS].agg(["mean", "std"])*100
    cells.columns = ["_".join(c) for c in cells.columns]
    cells.to_csv(OUT/"settings.csv")
    print("BEGIN SETTINGS")
    print(cells.round(3).to_csv())
    print("END SETTINGS")
    print("BEGIN DRAWS")
    print(level.round(3).to_csv())
    print("END DRAWS")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "fit":
        fit(int(sys.argv[2]))
    else:
        report()
