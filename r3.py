"""Run inside the pinned RW_IFRVFL checkout. See README.md."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import statistics
import sys

JOBS, SLOTS = 20, 4
EXPS = ["benchmark", "case_study", "label_noise", "feature_noise"]
OUT = Path("output")


def plan():
    import experiments as ex
    import models as m
    tasks = [t for e in EXPS for t in ex.all_tasks(e, models=m.PHASE1_MODELS)]
    assert len(set(tasks)) == len(tasks) == 1950
    for ds in {t[1] for t in tasks}:
        assert Path("splits", ds+".npz").is_file(), ds
    # Approximate run times only affect placement. Every task uses the original protocol.
    def cost(t):
        secs = dict(adult=80, magic=72, diabetes=85, mushroom=95, phoneme=110,
                    halophilic=32, australian=18, wisconsin=15, mammographic=18, pima=16)
        factor = {"edRVFL": .8, "edRVFL-FIS-C": 1.17, "edRVFL-FIS-K": 1.0}
        return secs.get(t[1],10)*factor[t[2]]
    bins = [[] for _ in range(JOBS*SLOTS)]
    loads = [0.]*len(bins)
    for task in sorted(tasks,key=lambda t:(-cost(t),t)):
        j = min(range(len(loads)),key=loads.__getitem__)
        loads[j] += cost(task)
        bins[j].append(task)
    return bins


def execute(tasks):
    import run
    run.OUT = str(OUT/"folds")
    return run.run_slot(tasks)


def check(rows, tasks):
    def key(r):
        return (r["experiment"],r["dataset"],r["model"],float(r["label_noise"]),
                float(r["feat_noise"]),int(r["fold"]))
    assert len(rows) == len(tasks) and {key(r) for r in rows} == set(tasks), "Fold coverage mismatch"
    for row in rows:
        for metric in ("accuracy","f1_macro","f1_minority","auc","inner_f1"):
            v = float(row[metric])
            assert math.isfinite(v) and 0 <= v <= 1, row


def read(files):
    rows = []
    for p in sorted(files):
        with p.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def save(file, rows):
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.open("w",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def shard(i):
    assert 0 <= i < JOBS
    bins = plan()[i*SLOTS:(i+1)*SLOTS]
    tasks = sum(bins,[])
    print("Planned",len(tasks),"folds in job",i,flush=True)
    with ProcessPoolExecutor(SLOTS) as pool:
        logs = list(pool.map(execute,bins))
    assert not any(s.startswith("FAIL") for log in logs for s in log)
    rows = read((OUT/"folds").glob("*/*.csv"))
    check(rows,tasks)
    save(OUT/f"shard-{i:02d}.csv",rows)
    print("Verified",len(rows),"folds")


def merge():
    import models
    from itertools import groupby
    rows = read([OUT/f"shard-{i:02d}.csv" for i in range(JOBS)])
    check(rows,sum(plan(),[]))
    fields = ["experiment","dataset","model","label_noise","feat_noise"]
    key = lambda r: tuple(r[c] for c in fields)
    rows.sort(key=lambda r:(key(r),int(r["fold"])))
    summary = []
    for group, items in groupby(rows,key=key):
        parts = list(items)
        assert len(parts)==10
        out = dict(zip(fields,group),folds=len(parts))
        for col in ["accuracy","f1_macro","f1_minority","auc","fit_s","predict_s","tune_s"]:
            values = [float(r[col]) for r in parts]
            out[col+"_mean"] = statistics.mean(values)
            out[col+"_sd"] = statistics.stdev(values)
        summary.append(out)
    assert len(summary)==195
    target = Path("report")
    save(target/"phase1_all.csv",rows)
    save(target/"phase1_summary.csv",summary)
    (target/"configs.json").write_text(json.dumps({name:models.configs(name)
                                      for name in models.PHASE1_MODELS},indent=2))
    (target/"provenance.json").write_text(json.dumps({k:os.getenv(k) for k in
        ["GITHUB_REPOSITORY","GITHUB_SHA","GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT"]},indent=2))
    print("Verified all 1,950 folds and 195 complete groups.")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        shard(int(sys.argv[1]))
