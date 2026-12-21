"""Invariants for the three-method experiment. Run from the pinned data directory."""
from focus import *
from extensions import EnsembleRWIFRVFL
from edrvfl import EnsembleDeepRVFL


def test():
    jobs = tasks()
    assert len(D.BENCHMARK)==len(set(D.BENCHMARK))==14
    assert EX.NOISE_LEVELS==[.05,.1,.2,.3,.4]
    assert len(jobs)==len(set(jobs))==4620 and len(expected(jobs))==6300
    bins=plan()
    assert min(map(len,bins))>0 and sorted(sum(bins,[]))==sorted(jobs)
    for d in D.BENCHMARK:
        assert Path('splits',d+'.npz').is_file()
        x,y,_ = D.load(d)
        assert len(E.outer_splits(d,y))==10
        for m in F.NAMES:
            assert sum(t[1]==d and t[2]==m for t in jobs)==110
    for name in F.NAMES:
        cfg=M.configs(name)
        assert len(set(map(str,cfg)))==len(cfg)==30
        assert set(p['alpha'] for p in cfg)==set(F.GRID)
    for gated, plain in zip(M.configs(F.CONS), M.configs(F.FINE)):
        assert {k:v for k,v in gated.items() if k!='min_votes'}==plain
    x,y,_ = D.load('heart')
    A = D.make_preprocessor(x).fit_transform(x)
    a,b=A[:200],A[200:]
    labels=y[:200]
    t=2*labels-1
    votes=F.cross_votes(a,t,42)
    for i in [0,45,60,93,156]:
        altered=t.copy()
        altered[i]*=-1
        assert F.cross_votes(a,altered,42)[i]==5-votes[i]
    gate=F.GatedEnsemble(n_hidden=50, lam=.1, alpha=1., min_votes=4).fit(a,labels)
    for rows, proposed, changed in gate.events_:
        np.testing.assert_array_equal(changed, proposed & (votes[rows]>=4))
    p=dict(n_hidden=50,lam=.1,alpha=.75)
    ref=EnsembleRWIFRVFL(n_estimators=10,n_jobs=1,k_values=F.K,**p).fit(a,labels)
    new=F.GatedEnsemble(**p).fit(a,labels)
    np.testing.assert_allclose(ref.decision_function(b),new.decision_function(b),atol=1e-9)
    for kind in ('selu','sigmoid','relu'):
        p=dict(n_hidden=128, n_layers=3, C=1., activation=kind)
        ref=EnsembleDeepRVFL(**p).fit(a,labels)
        deep=F.WeightedDeep(**p,alpha=0.,sigma_scale=1.,k=9).fit(a,labels)
        np.testing.assert_allclose(ref.predict_proba(b), deep.predict_proba(b), atol=1e-9)
    for name in F.NAMES:
        m=M.build(name,**M.configs(name)[0]).fit(a,labels)
        assert np.isfinite(E.scores_of(m,b)).all()
        assert np.isin(m.predict(b),[0,1]).all()
    print('Verified 14 datasets, three methods, 4,620 folds, 1,680 extra fits, held-out votes and reference parity')


if __name__=='__main__':
    test()
