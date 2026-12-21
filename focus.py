"""Run the three selected methods against the archived benchmark splits."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import json
import platform
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
import datasets as D
import evaluate as E
import experiments as EX
import models as M
import rw_ifrvfl as R
import focus_models as F

F.register()
SHARDS, WORKERS = 128, 4
SEEDS = (42, 0, 1, 2, 3)
KEY = ['experiment','dataset','model','label_noise','feat_noise','fold','seed']
METRICS = ['accuracy','f1_macro','f1_minority','auc']
OUT = Path('focus_parts')
UPSTREAM = 'a8208c51fd3f4ac45302d53582f0526abb30f3da'


def tasks():
    conditions = [('benchmark', 0., 0.)]
    conditions += [('label_noise', a, 0.) for a in EX.NOISE_LEVELS]
    conditions += [('feature_noise', 0., a) for a in EX.NOISE_LEVELS]
    return [(exp, ds, m, rate, feat, f) for ds in D.BENCHMARK for m in F.NAMES
            for exp, rate, feat in conditions for f in range(10)]


def expected(batch):
    return [t+(seed,) for t in batch for seed in (SEEDS if t[0]=='benchmark' else [42])]


def plan():
    # Balance tasks using previous runner timings without consulting model scores.
    bins = [[] for _ in range(SHARDS*WORKERS)]
    times = np.zeros(len(bins))
    def cost(t):
        exp, ds, model, *_ = t
        fit, tune = {
            'adult': (145,40), 'diabetes': (160,24), 'magic': (14,25),
            'mushroom': (5,35), 'phoneme': (2,30)
        }.get(ds,(.15,10))
        if model==F.DEEP:
            fit, tune = {'adult':(30,65),'diabetes':(40,45),'magic':(4,48),
                         'mushroom':(2,50),'phoneme':(2,65)}.get(ds,(.1,9))
        return (fit*(5 if exp=='benchmark' else 1)+tune)*(1.2 if model==F.CONS else 1)
    for task in sorted(tasks(), key=lambda t:(-cost(t), t)):
        idx = int(times.argmin())
        bins[idx].append(task)
        times[idx] += cost(task)
    return bins


def audit(events, clean, observed):
    # Count training appearances at which a target decision was made.
    # For ensembles each in-bag appearance has a separate signed score.
    counts = np.zeros((2,6), dtype=int)
    for rows, proposed, reversed_ in events:
        corrupt = clean[rows] != observed[rows]
        assert np.all(~reversed_ | proposed)
        for c in (0,1):
            keep = clean[rows] == c
            counts[c] += [keep.sum(), (keep & corrupt).sum(), (keep & proposed).sum(),
                          (keep & reversed_).sum(), (keep & reversed_ & corrupt).sum(),
                          (keep & reversed_ & ~corrupt).sum()]
    fields = ['appearances','injected','proposed','reversed_n','restored','wrongly_reversed']
    return {k+suffix:int(v) for suffix, vals in [('', counts.sum(0)),('_0',counts[0]),('_1',counts[1])]
            for k,v in zip(fields, vals)}


def evaluate(task, X, y):
    exp, ds, name, rate, feat, fold = task
    tr, te = E.outer_splits(ds, y)[fold]
    noise_seed = E.SEED+fold
    R.clear_cache()
    F._vote_cache.clear()
    params, inner, tune = E.tune(name, X, y, tr, rate, feat, noise_seed)
    assert np.isfinite(inner)
    pre = D.make_preprocessor(X.iloc[tr]).fit(X.iloc[tr])
    A = E.gaussian_feature_noise(pre.transform(X.iloc[tr]), feat, noise_seed)
    B = pre.transform(X.iloc[te])
    observed = E.flip_labels(y[tr], rate, noise_seed)
    results = []
    for seed in (SEEDS if exp=='benchmark' else [42]):
        R.clear_cache()
        F._vote_cache.clear()
        model = M.build(name, **params)
        model.random_state = seed
        start = time.perf_counter()
        model.fit(A, observed)
        fitted = time.perf_counter()
        pred = model.predict(B)
        score = E.scores_of(model, B)
        end = time.perf_counter()
        stats = E.metrics(y[te],pred,score)
        recall = recall_score(y[te], pred, labels=[0,1], average=None, zero_division=0)
        results.append(dict(zip(KEY, task+(seed,)), **stats, **audit(model.events_,y[tr],observed),
                            recall0=recall[0], recall1=recall[1], params=json.dumps(params,sort_keys=True),
                            train_n=len(tr), alpha=params['alpha'], inner_f1=inner,
                            tune_s=tune if seed==42 else 0., fit_s=fitted-start, predict_s=end-fitted,
                            host=platform.processor(), python=platform.python_version()))
        del model
    return results


def group(batch):
    last = None
    rows = []
    for task in batch:
        ds = task[1]
        if last != ds:
            assert Path('splits',ds+'.npz').is_file()
            X,y,_ = D.load(ds)
            last = ds
        start = time.perf_counter()
        rows.extend(evaluate(task,X,y))
        print(task, round(time.perf_counter()-start,1),'s',flush=True)
    return rows


def verify(df,batch):
    target = expected(batch)
    assert len(df)==len(target) and not df.duplicated(KEY).any()
    assert set(df[KEY].itertuples(index=False,name=None))==set(target)
    assert df[METRICS].ge(0).all().all() and df[METRICS].le(1).all().all()
    assert (df.reversed_n==df.restored+df.wrongly_reversed).all()
    assert (df.proposed>=df.reversed_n).all() and (df.injected>=df.restored).all()
    assert (df.loc[df.alpha<=.5,'reversed_n']==0).all()
    assert (df.loc[df.label_noise==0,'injected']==0).all()
    assert df.groupby(KEY[:-1]).params.nunique().eq(1).all()


def train(i):
    assert 0<=i<SHARDS
    batches = plan()[i*WORKERS:(i+1)*WORKERS]
    with ProcessPoolExecutor(WORKERS) as pool:
        df = pd.DataFrame(sum(pool.map(group,batches), []))
    verify(df,sum(batches,[]))
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT/f'batch-{i:03}.csv',index=False)


def report():
    df = pd.concat([pd.read_csv(OUT/f'batch-{i:03}.csv') for i in range(SHARDS)],ignore_index=True)
    verify(df,tasks())
    main = df[df.seed==42].sort_values(KEY)
    clean = df[df.experiment=='benchmark'].sort_values(KEY)
    assert len(main)==4620 and len(clean)==2100
    assert main.groupby(['model','experiment']).dataset.nunique().eq(14).all()
    dest = Path('focus_results')
    dest.mkdir(exist_ok=True)
    main.to_csv(dest/'all_folds.csv',index=False)
    clean.to_csv(dest/'clean_seed_folds.csv',index=False)
    groupkey = KEY[:5]
    summary = main.groupby(groupkey)[METRICS+['recall0','recall1','fit_s','predict_s','tune_s']].agg(['mean','std'])
    assert len(summary)==462
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(dest/'summary.csv')
    summary.groupby(['experiment','model','label_noise','feat_noise']).mean().filter(regex='_mean$').to_csv(dest/'means.csv')
    stable = clean.groupby(['model','dataset','seed'])[METRICS].mean().groupby(['model','dataset']).agg(['mean','std'])
    stable.columns = ['_'.join(c) for c in stable.columns]
    stable.to_csv(dest/'stability.csv')
    cols = [c for c in main if c.startswith(('appearances','injected','proposed','reversed_n','restored','wrongly_reversed'))]
    diag = main.groupby(groupkey)[cols].sum()
    for suffix in ('','_0','_1'):
        def col(k):
            return diag[k+suffix]
        diag['precision'+suffix] = col('restored')/col('reversed_n').replace(0,np.nan)
        diag['correction_recall'+suffix] = col('restored')/col('injected').replace(0,np.nan)
        diag['false_reversal_rate'+suffix] = col('wrongly_reversed')/(col('appearances')-col('injected')).replace(0,np.nan)
    diag.to_csv(dest/'corrections.csv')
    (dest/'search.json').write_text(json.dumps({m:M.configs(m) for m in F.NAMES},indent=2))
    (dest/'provenance.json').write_text(json.dumps(dict(run=os.getenv('GITHUB_RUN_ID'),sha=os.getenv('GITHUB_SHA'),
        upstream=UPSTREAM,datasets=D.BENCHMARK,models=F.NAMES,noise=EX.NOISE_LEVELS,seeds=SEEDS),indent=2))
    print('Verified',len(main),'primary folds and',len(clean),'clean five-seed rows')


if __name__=='__main__':
    if sys.argv[1]=='report':
        report()
    else:
        train(int(sys.argv[1]))
