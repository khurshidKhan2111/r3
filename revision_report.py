"""Merge complete fold sets, audit correction and compare at dataset level."""
from pipeline import *
from scipy.stats import wilcoxon,rankdata,friedmanchisquare
from sklearn.metrics import recall_score
from sklearn.preprocessing import MinMaxScaler

TARGET=Path("report")
MAIN=ORIGINAL+P1+list(ADDED)[:7]


def correction(block):
    rows=[]
    for (ds,fold),g in block.groupby(["dataset","fold"]):
        core.clear_cache()
        X,y,_=D.load(ds)
        tr,te=E.outer_splits(ds,y)[fold]
        pre=D.make_preprocessor(X.iloc[tr]).fit(X.iloc[tr])
        A,B=pre.transform(X.iloc[tr]),pre.transform(X.iloc[te])
        clean=y[tr]
        norm=MinMaxScaler().fit_transform(A)
        idx=core.neighbours(norm,50)
        for r in g.itertuples():
            obs=E.flip_labels(clean,r.label_noise,42+fold)
            flipped=(obs!=clean)
            par=ast.literal_eval(r.params)
            alpha,k=par["alpha"],par["k"]
            near=idx[:,:k]
            clean_nu=(clean[near]!=clean[:,None]).mean(1)
            nu=(obs[near]!=obs[:,None]).mean(1)
            model=core.RWIFRVFL(**par).fit(A,obs)
            changed=model.targets_!=(2*obs-1)
            pred=model.predict(B)
            rec=recall_score(y[te],pred,labels=[0,1],average=None,zero_division=0)
            centers=np.stack([norm[obs==c].mean(0) for c in (0,1)])
            gauss=np.exp(-np.sum((norm-centers[obs])**2,axis=1)/(2*model.sigma_**2))
            ideal=(1-alpha)+alpha*(gauss*r.label_noise-(1-r.label_noise))<0
            def rate(values,mask):
                return float(values[mask].mean()) if mask.any() else np.nan
            rows.append(dict(dataset=ds,fold=fold,model=r.model,noise=r.label_noise,
                    alpha=alpha,eligible=alpha>.5,active=bool(changed.any()),k=k,
                    train_n=len(obs),injected=int(flipped.sum()),reversed_n=int(changed.sum()),
                    restored=int((changed&flipped).sum()),wrongly_reversed=int((changed&~flipped).sum()),
                    precision=rate(flipped,changed),recall=rate(changed,flipped),
                    false_reversal_rate=rate(changed,~flipped),
                    reversed0=rate(changed,clean==0),reversed1=rate(changed,clean==1),
                    test_recall0=rec[0],test_recall1=rec[1],
                    flipped_neighbours_majority=rate(flipped[near].mean(1)>.5,flipped),
                    observed_majority_supports_wrong_label=rate(nu<.5,flipped),
                    clean_nu=clean_nu.mean(),observed_nu=nu.mean(),
                    flipped_clean_nu=rate(clean_nu,flipped),flipped_observed_nu=rate(nu,flipped),
                    idealized_recall=rate(ideal,flipped),accuracy=r.accuracy,
                    replay_accuracy_error=abs((pred==y[te]).mean()-r.accuracy)))
    return pd.DataFrame(rows)


def stats(df):
    out=[]
    ranks=[]
    for exp,g in df[df.model.isin(MAIN)].groupby("experiment"):
        if exp=="case_study":continue
        for metric in ("accuracy","f1_macro","auc"):
            # Reduce all levels and folds to one mean per dataset.
            a=g.groupby(["dataset","model"])[metric].mean().unstack()[MAIN]
            assert not a.isna().any().any()
            assert len(a)==(14 if exp=="benchmark" else 5)
            stat,p=friedmanchisquare(*[a[m] for m in MAIN])
            for model,rank in a.rank(axis=1,ascending=False).mean().items():
                ranks.append(dict(experiment=exp,metric=metric,model=model,mean_rank=rank,
                                  friedman_stat=stat,friedman_p=p,n_datasets=len(a)))
            family=[]
            for m in MAIN:
                if m=="RW-IFRVFL":continue
                d=np.round((a["RW-IFRVFL"]-a[m]).to_numpy(),12)
                nz=d[d!=0]
                p=wilcoxon(nz,method="auto").pvalue if len(nz) else 1.
                weights=rankdata(abs(nz))
                rb=np.dot(weights,np.sign(nz))/weights.sum() if len(nz) else 0.
                ci=np.percentile(np.random.default_rng(42).choice(d,(10000,len(d))).mean(1),[2.5,97.5])
                family.append(dict(experiment=exp,metric=metric,comparator=m,n=len(d),
                    wins=sum(d>0),ties=sum(d==0),losses=sum(d<0),difference_pp=d.mean()*100,
                    lower_pp=ci[0]*100,upper_pp=ci[1]*100,rank_biserial=rb,p=p))
            adjusted=0.
            for j,row in enumerate(sorted(family,key=lambda x:x["p"])):
                adjusted=max(adjusted,min(1.,row["p"]*(len(family)-j)))
                row["holm_p"]=adjusted
            out.extend(family)
    return pd.DataFrame(out),pd.DataFrame(ranks)


def report():
    TARGET.mkdir(exist_ok=True)
    df=pd.read_csv("selected/all.csv")
    validate(df,tasks(ORIGINAL+P1+list(ADDED)))
    df.to_csv(TARGET/"all_folds.csv",index=False)
    summary=df.groupby(KEY[:-1])[METRICS+["fit_s","predict_s","tune_s"]].agg(["mean","std"])
    assert len(summary)==1625
    summary.columns=["_".join(c) for c in summary.columns]
    summary.to_csv(TARGET/"summary.csv")
    paired,ranks=stats(df)
    paired.to_csv(TARGET/"paired.csv",index=False)
    ranks.to_csv(TARGET/"ranks.csv",index=False)
    original=df[(df.experiment=="benchmark")&df.model.isin(STABLE)].assign(seed=42)
    extra=collect("stability")
    assert len(extra)==5600
    for s in SEEDS:validate(extra[extra.seed==s],[t for t in tasks(STABLE) if t[0]=="benchmark"])
    all_seeds=pd.concat([original,extra],ignore_index=True)
    all_seeds.to_csv(TARGET/"seed_folds.csv",index=False)
    per_seed=all_seeds.groupby(["dataset","model","seed"])[METRICS].mean()
    ss=per_seed.groupby(["dataset","model"]).agg(["mean","std"])
    ss.columns=["_".join(c) for c in ss.columns]
    ss.to_csv(TARGET/"seed_summary.csv")
    audit=correction(df[df.model.isin(["RW-IFRVFL","RW-fine"]) &
                       df.experiment.isin(["benchmark","label_noise"]) & df.dataset.isin(ex.NOISE_DATASETS)])
    assert len(audit)==600
    audit.to_csv(TARGET/"correction.csv",index=False)
    for name,a in [("overall",audit),("eligible",audit[audit.eligible])]:
        a.groupby(["model","dataset","noise"]).mean(numeric_only=True).to_csv(TARGET/f"{name}_diagnostics.csv")
    # The old weighting controls and prior sensitivity sweeps have their own task keys.
    archived=[]
    for exp in ["ablation","ablation_label","ablation_feature","sensitivity","sensitivity_label","sensitivity_case"]:
        old=pd.read_csv(f"results/{exp}_all.csv")
        assert not old.duplicated(KEY).any()
        assert len(old)==len(ex.all_tasks(exp))
        archived.append(old)
    old=pd.concat(archived,ignore_index=True)
    old.to_csv(TARGET/"prior_controls.csv",index=False)
    half=old[old.model=="comp:alpha_half"].copy()
    half["experiment"]=half.experiment.map({"ablation":"benchmark","ablation_label":"label_noise","ablation_feature":"feature_noise"})
    controls=pd.concat([df[df.model.isin(["RW-IFRVFL","RVFL","RW-fine","RW-unscaled","RW-keep-target"]) &
                          (df.experiment!="case_study")],half])
    controls.groupby(["experiment","label_noise","feat_noise","model"])[METRICS].mean().to_csv(TARGET/"ablation.csv")
    (TARGET/"search.json").write_text(json.dumps({m:M.configs(m) for m in ADDED},indent=2))
    (TARGET/"provenance.json").write_text(json.dumps(dict(upstream="a8208c51fd3f4ac45302d53582f0526abb30f3da",
        phase1_run=50821677894,revision_run=os.getenv("GITHUB_RUN_ID"),revision_sha=os.getenv("GITHUB_SHA"),
        max_audit_accuracy_discrepancy=float(audit.replay_accuracy_error.max())),indent=2))
    print("Validated 16,250 comparisons, 5,600 extra seed fits and 600 diagnostic records")


if __name__=="__main__":report()
