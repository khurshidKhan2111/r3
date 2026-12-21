"""Parallel job planner. Run in the pinned upstream checkout with the r3 overlay."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import ast
import json
import sys
import time
import platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import datasets as D
import evaluate as E
import experiments as ex
import models as M
import rw_ifrvfl as core
import rvfl_variants as rv
from revision_models import register, ADDED
from threadpoolctl import threadpool_limits

P1 = ["edRVFL","edRVFL-FIS-K","edRVFL-FIS-C"]
ORIGINAL = list(M.BASELINES)+["RW-IFRVFL"]
EXPS = ["benchmark","case_study","label_noise","feature_noise"]
STABLE = ["RVFL","IFRVFLC","RW-IFRVFL"]+P1+list(ADDED)[:3]+["IF-edRVFL-repro"]
SEEDS = [0,1,2,3]
KEY = ["experiment","dataset","model","label_noise","feat_noise","fold"]
METRICS = ["accuracy","f1_macro","f1_minority","auc"]
register()
OUT = Path("pieces")
SHARDS = {"train":120, "stability":16}
WORKERS = 4


def tasks(names):
    return [(exp,ds,name,ln,fn,f) for exp in EXPS
            for _,ds,_,ln,fn,f in ex.all_tasks(exp,models=["RW-IFRVFL"]) for name in names]


def validate(df, expected):
    got = list(df[KEY].itertuples(index=False,name=None))
    if len(got)!=len(expected) or set(got)!=set(expected) or len(set(got))!=len(got):
        raise ValueError(f"Unexpected, missing or duplicate folds, got {len(got)} vs {len(expected)}")
    score=df[METRICS].to_numpy(float)
    assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1


def previous():
    original = pd.concat([pd.read_csv(f"results/{exp}_all.csv") for exp in EXPS],ignore_index=True)
    original = original[original.model.isin(ORIGINAL)].copy()
    validate(original,tasks(ORIGINAL))
    first = pd.read_csv("previous/phase1_all.csv")
    validate(first,tasks(P1))
    return pd.concat([original.assign(source="upstream"),first.assign(source="phase1")],ignore_index=True)


def weight(t):
    _,d,m,*_ = t
    small,large = {"Ensemble-RWIFRVFL":(12,42),"edRWIFRVFL-AE":(6,20),
        "edRWIFRVFL-CNN1D":(22,95),"kNN-RVFL":(2,5),"IF-edRVFL-repro":(8,85),
        "TabM":(38,190),"MLP-GCE":(10,48)}.get(m,(2,6))
    if d=="halophilic" and m=="edRWIFRVFL-CNN1D":return 350
    if d in ("adult","mushroom") and m=="edRWIFRVFL-CNN1D":return 370
    if d=="phoneme":return 1.6*large
    if d in D.LARGE:return large
    return small*(1.5 if d in ("wisconsin","australian","pima","mammographic","halophilic") else 1.)


def partition(phase):
    if phase=="train":
        jobs=tasks(ADDED)
    else:
        jobs=[t for t in tasks(STABLE) if t[0]=="benchmark"]
    bins = [[] for _ in range(WORKERS*SHARDS[phase])]
    loads=np.zeros(len(bins))
    for t in sorted(jobs,key=lambda t:(-weight(t),t)):
        j=int(loads.argmin())
        bins[j].append(t)
        loads[j]+=weight(t)
    assert len(set(jobs))==len(jobs)==sum(map(len,bins))
    return bins


def seed_fit(name,p,seed,X,y,tr,te):
    # Change only the initialization after selecting the original hyperparameters.
    model = M.build(name,**p)
    import revision_models as R
    if isinstance(model,R.IFDeep): model.seed=seed
    else:
        assert hasattr(model,"random_state"),name
        model.random_state=seed
    A,B=X[tr],X[te]
    start=time.perf_counter()
    model.fit(A,y[tr])
    fitted=time.perf_counter()
    pred=model.predict(B)
    score=E.scores_of(model,B)
    return dict(E.metrics(y[te],pred,score),fit_s=fitted-start,predict_s=time.perf_counter()-fitted)


def run_group(args):
    phase,group = args
    with threadpool_limits(limits=1):
        if phase=="stability":
            saved=pd.read_csv("selected/clean.csv").set_index(KEY)
        last=None
        rows=[]
        for task in group:
            exp,ds,name,ln,fn,f=task
            if ds!=last:
                assert Path("splits",ds+".npz").exists()
                X,y,_=D.load(ds)
                last=ds
            core.clear_cache()
            rv._D2_CACHE.clear()
            start=time.perf_counter()
            if phase=="train":
                row,=E.run_outer(name,X,y,ds,label_noise=ln,feat_noise=fn,folds=[f])
                assert np.isfinite(row['inner_f1'])
                row.update(experiment=exp,wall_s=time.perf_counter()-start,host_cpu=platform.processor(),
                           host_cores=os.cpu_count(),host_os=platform.platform(),python=platform.python_version())
                rows.append(row)
            else:
                tr,te=E.outer_splits(ds,y)[f]
                pre=D.make_preprocessor(X.iloc[tr]).fit(X.iloc[tr])
                A=pre.transform(X)
                params=ast.literal_eval(saved.loc[task,"params"])
                for seed in SEEDS:
                    out=seed_fit(name,params,seed,A,y,tr,te)
                    rows.append(dict(zip(KEY,task),seed=seed,params=repr(params),**out))
            print(phase,task,round(time.perf_counter()-start,2),"seconds",flush=True)
    return rows


def train(phase,index):
    assert 0<=index<SHARDS[phase]
    groups=partition(phase)[index*WORKERS:(index+1)*WORKERS]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows=sum(pool.map(run_group,[(phase,g) for g in groups]),[])
    df=pd.DataFrame(rows)
    for chunk in ([df] if phase=="train" else [df[df.seed==s] for s in SEEDS]):
        validate(chunk,sum(groups,[]))
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT/f"{phase}-{index:03d}.csv",index=False)


def collect(phase):
    return pd.concat([pd.read_csv(OUT/f"{phase}-{i:03d}.csv") for i in range(SHARDS[phase])],
                      ignore_index=True)


def combine():
    new=collect("train")
    validate(new,tasks(ADDED))
    df=pd.concat([previous(),new.assign(source="revision")],ignore_index=True)
    validate(df,tasks(ORIGINAL+P1+list(ADDED)))
    path=Path("selected")
    path.mkdir(exist_ok=True)
    df.sort_values(KEY).to_csv(path/"all.csv",index=False)
    clean=df[(df.experiment=="benchmark") & df.model.isin(STABLE)]
    assert len(clean)==1400
    clean.to_csv(path/"clean.csv",index=False)
    print("Validated",len(df),"folds including 9,750 reused results")


def smoke(neural=True):
    from extensions import signed
    x,y,_=D.load("heart")
    a=D.make_preprocessor(x).fit_transform(x)
    t=2*y-1
    for alpha in [0.,.5,.75,1.]:
        ref=core.RWIFRVFL(alpha=alpha).fit(a,y)
        _,_,_,w,target=signed(ref.scaler_.transform(a),t,9,1.5,alpha)
        np.testing.assert_allclose(w,ref.weights_)
        np.testing.assert_array_equal(target,ref.targets_)
    for name in ADDED:
        params=M.configs(name)
        assert len(params)==30 and len(set(map(str,params)))==30,name
        if name in ("MLP-GCE","TabM") and not neural:continue
        model=M.build(name,**params[0]).fit(a[:200],y[:200])
        assert np.isfinite(E.scores_of(model,a[200:])).all()
        assert np.isin(model.predict(a[200:]),[0,1]).all()
        if name=="RW-keep-target":np.testing.assert_array_equal(model.targets_,t[:200])
    assert sorted(set(p["alpha"] for p in M.configs("RW-fine")))==[0,.5,.55,.6,.65,.7,.75,.8,.85,.9,1.]
    for phase in SHARDS:
        bins=partition(phase)
        assert len(bins)==SHARDS[phase]*WORKERS and min(map(len,bins))>0
    print("Signed weights, classifiers, parameter sampling and partitions checked")


if __name__=="__main__":
    phase=sys.argv[1]
    if phase=="combine":combine()
    elif phase=="smoke":smoke()
    else:train(phase,int(sys.argv[2]))
