"""Repeated noise draws for TabM and the two ensembles. Run in the pinned upstream checkout with the r3 overlay.

RW-IFRVFL-E (refined trust), RW-IFRVFL-EC (consensus check) and TabM at 30% and 40% label noise on the 14
benchmarks. Outer folds, 30 settings and inner selection are those of the earlier runs. New are the noise and
the random weights: draws 1 to 9 on the nine small benchmarks, 1 and 2 on the five large ones. Draw r has the
noise that the RVFL-type networks had in all14.py and final14.py, so all comparisons are paired. Draw 0 is
known from the earlier runs and is not computed again.

Comparisons fixed before this run, on accuracy averaged over 30% and 40% label noise and over all draws,
draw 0 included, 14 benchmarks, exact two-sided signed-rank test:
  Primary  RW-IFRVFL-E against TabM.
  A        RW-IFRVFL-EC against TabM, RW-IFRVFL-E against RW-IFRVFL-EC, and both against Ens-RVFL, which is
           ten networks without evidence. Holm-adjusted.
  B        RW-IFRVFL-E against RVFL-ext, IFRVFLC-ext, edRVFL-ext, edRVFL-FIS-K-ext, edRVFL-FIS-C-ext and
           WedRVFL. Holm-adjusted.
  C        The same for RW-IFRVFL-EC. Holm-adjusted.
Also the share of reversed labels that had been wrong, RW-IFRVFL-EC against RW-IFRVFL-E. Macro-F1 and AUC are
descriptive. Seen before this run: draw 0 of all methods and all draws of the RVFL-type networks.

python repeat14.py check | fit SHARD | report
"""
import all14 as Z  # Sets the thread limits and registers the earlier methods first.
import ensemble14 as A
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import datasets as D
import evaluate as E
import focus
import focus_models as F
import models as M
import revision_models as R

SHARDS = 60
MODELS = ["TabM", F.FINE, F.CONS]
Z.PARTS, OUT = Path("repeat14_parts"), Path("repeat14_results")
LAST = []  # Label decisions of the ensemble that was fitted last.
# Mean seconds per fold of MODELS in the earlier runs. Used for placement only.
SECONDS = {"adult": (697, 180, 143), "australian": (131, 10, 11), "breast": (58, 7, 8), "diabetes": (522, 180, 170),
           "heart": (44, 6, 5), "horse-colic": (85, 9, 10), "ionosphere": (63, 6, 6), "magic": (635, 27, 26),
           "mammographic": (169, 7, 7), "monk-2": (89, 6, 6), "mushroom": (641, 45, 45), "phoneme": (858, 27, 27),
           "pima": (130, 7, 6), "wisconsin": (110, 8, 9)}


class Ensemble(F.GatedEnsemble):
    """The ensemble of the earlier run. It remembers its label decisions for the counts."""
    def fit(self, X, y):
        super().fit(X, y)
        LAST[:] = [self.events_]
        return self


class TabM(R.Neural):
    """TabM with the random weights of the current draw. The earlier code sets the seed 42 inside fit."""
    def fit(self, X, y):
        import torch
        plain = torch.manual_seed
        torch.manual_seed = lambda _: plain(A.INIT[0])
        try:
            return super().fit(X, y)
        finally:
            torch.manual_seed = plain


M.REGISTRY["TabM"] = (lambda **p: TabM("TabM", **p), M.REGISTRY["TabM"][1])
for _m in (F.FINE, F.CONS):
    M.REGISTRY[_m] = (lambda **p: Ensemble(random_state=A.INIT[0], **p), {})
Z.cost = lambda t: SECONDS[t[1]][MODELS.index(t[2])]
_task = Z.run_task


def run_task(t, X, y):
    row = _task(t, X, y)
    if t[2] != "TabM":  # Count the decisions of the final fit.
        _, ds, _, ln, _, draw, f = t
        tr = E.outer_splits(ds, y)[f][0]
        row.update(focus.audit(LAST[0], y[tr], E.flip_labels(y[tr], ln, 42+f+1000*draw)))
    return row


Z.run_task = run_task


def tasks():
    return [("label_noise", d, m, ln, 0., r, f) for d in D.BENCHMARK for m in MODELS for ln in A.HIGH
            for r in range(1, A.draws(d)) for f in range(10)]


def fit(shard):
    bins = Z.spread(tasks(), SHARDS*Z.WORKERS)[0]
    Z.run(sum(bins[shard*Z.WORKERS:(shard+1)*Z.WORKERS], []), Z.PARTS/f"part-{shard:03d}.csv")


def check():
    todo = tasks()
    assert len(todo) == len(set(todo)) == 5460
    for m in MODELS:
        assert len({repr(sorted(p.items())) for p in M.configs(m)}) == 30, m
    again = [("label_noise", d, m, ln, 0., 0, f) for d, ln, f in (("heart", .3, 1), ("ionosphere", .4, 2)) for m in MODELS]
    fresh = [("label_noise", "heart", m, .3, 0., 1, 1) for m in MODELS]
    rows = pd.DataFrame(Z.run(again+fresh, Z.PARTS/"check.csv"))
    assert len(rows) == len(again)+len(fresh), "A model failed. See the warnings above"
    # Draw 0 must repeat the archived folds, with the same label decisions.
    ens = Z.archive("focus-14-results/all_folds.csv")
    old = pd.concat([Z.archive("revision-results/all_folds.csv").query("model == 'TabM'"), ens[ens.seed == 42]], ignore_index=True)
    a = rows[rows.draw == 0].merge(old, on=[k for k in Z.KEY if k != "draw"], suffixes=("", "_old"))
    a["gap"] = (a.accuracy-a.accuracy_old).abs()
    print(a[["dataset", "model", "accuracy", "accuracy_old", "gap"]].to_string(index=False))
    b = a[a.model != "TabM"]
    assert len(a) == len(again) and b.gap.max() < 1e-9 and a.gap.max() < .03  # TabM may round differently on another processor.
    counts = [c for c in b if c+"_old" in b and c.startswith(("appearances", "injected", "proposed", "reversed_n", "restored", "wrongly"))]
    assert len(counts) == 18 and all((b[c] == b[c+"_old"]).all() for c in counts)
    load = Z.spread(todo, SHARDS*Z.WORKERS)[1]
    print(f"Checked 5,460 folds. About {load.max()/60:.0f} min per job, {load.sum()/3600:.0f} CPU hours")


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
    level = 100*new.groupby(["dataset", "model"])[Z.METRICS].mean()
    level.to_csv(OUT/"new_draws.csv")
    acc = level.accuracy.unstack()[MODELS]
    text = ["# Repeated draws, without draw 0", "The comparisons fixed in repeat14.py also need draw 0 and are made outside this job.",
            "## Mean accuracy (%) at 30-40% label noise", Z.md(acc.mean().rename("accuracy").reset_index()), "## By dataset", Z.md(acc.reset_index())]
    (OUT/"summary.md").write_text("\n\n".join(text)+"\n")
    print((OUT/"summary.md").read_text())


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "fit":
        fit(int(sys.argv[2]))
    else:
        report()
