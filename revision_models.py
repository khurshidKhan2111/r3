"""Additional comparisons for the pinned RW_IFRVFL protocol."""
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import MinMaxScaler
import models as M
import rw_ifrvfl as core
import rvfl_variants as variants
from extensions import EnsembleRWIFRVFL, AEEnsembleRWIFRVFL, CNNEnsembleRWIFRVFL, solve_weighted_ridge


class Ablation(core.RWIFRVFL):
    def fit(self, X, y):
        X, Z, t = self._setup(X, y)
        mu, nu, _, self.sigma_ = core.ifs_triple(X,t,self.k,self.sigma_scale,50)
        if self.rule == "unscaled":
            centers = np.stack([X[t==j].mean(axis=0) for j in [-1,1]])
            dist = np.linalg.norm(X-centers[(t>0).astype(int)],axis=1)
            mu = np.exp(-dist**2/(2*self.sigma_**2))
        s = (1-self.alpha)+self.alpha*mu-self.alpha*nu
        target = t if self.rule == "keep" else np.where(s<0,-t,t)
        self._solve(Z,np.abs(s),target)
        return self


class MajorityRVFL(core.RWIFRVFL):
    def fit(self, X, y):
        X, Z, t = self._setup(X, y)
        idx = core.neighbours(X,50)[:,:self.k]
        margin = t[idx].sum(axis=1)
        target = np.where(margin==0,t,np.sign(margin))
        self._solve(Z,np.ones(len(t)),target)
        return self


def kernel_score(X, y, sigma, radius):
    # Sajid et al., arXiv:2608.10007, Eqs. 13-18. Include self as in Eq. 17.
    within = np.empty(len(y))
    other = np.empty(len(y))
    for rows, d2 in variants._sq_dist_blocks(X):
        K = np.exp(-d2/(2*sigma**2))
        same = y[rows,None] == y[None,:]
        within[rows] = np.sum(K*same,axis=1)/same.sum(1)
        near = (2-2*K) <= radius**2
        other[rows] = (near & ~same).sum(1)/near.sum(1)
    mu = np.empty(len(y))
    for label in [0,1]:
        mask = y==label
        d = np.sqrt(np.maximum(1-2*within[mask]+within[mask].mean(),0))
        mu[mask] = 1-d/(d.max()+1e-6)
    nu = (1-mu)*other
    return np.where(nu==0,mu,np.where(mu<=nu,0,(1-nu)/(2-mu-nu)))


class IFDeep:
    """Independent equation-based reproduction, majority voting, sigmoid."""
    def __init__(self, n_hidden, n_layers, C, sigma, radius, random_state=42):
        self.n_hidden,self.n_layers,self.C = n_hidden,n_layers,C
        self.sigma,self.radius,self.seed = sigma,radius,random_state

    def fit(self,X,y):
        self.layers = []
        rng = np.random.default_rng(self.seed)
        Y = np.eye(2)[y]
        s = kernel_score(X,y,self.sigma,self.radius)
        inputs = X
        for _ in range(self.n_layers):
            W = rng.uniform(-1,1,(inputs.shape[1],self.n_hidden))
            H = expit(inputs@W)
            beta = solve_weighted_ridge(np.c_[H,inputs],Y,s**2,1/self.C)
            self.layers.append((W,beta))
            inputs = np.c_[H,X]
        return self

    def predict_proba(self,X):
        votes = []
        inputs = X
        for W,beta in self.layers:
            H = expit(inputs@W)
            votes.append((np.c_[H,inputs]@beta).argmax(1))
            inputs = np.c_[H,X]
        p = np.mean(votes,axis=0)
        return np.c_[1-p,p]

    def predict(self,X):
        return self.predict_proba(X).argmax(1)


class Neural:
    def __init__(self,kind,width,depth,dropout,lr,epochs,q=None):
        self.kind,self.width,self.depth = kind,width,depth
        self.dropout,self.lr,self.epochs,self.q = dropout,lr,epochs,q

    def fit(self,X,y):
        import torch
        from torch import nn
        torch.set_num_threads(1)
        torch.manual_seed(42)
        x = torch.tensor(X,dtype=torch.float32)
        labels = torch.tensor(y,dtype=torch.long)
        if self.kind=="TabM":
            from tabm import TabM
            self.net = TabM.make(n_num_features=X.shape[1],d_out=2,k=8,
                                 n_blocks=self.depth,d_block=self.width,dropout=self.dropout)
        else:
            layers = []
            size = X.shape[1]
            for _ in range(self.depth):
                layers += [nn.Linear(size,self.width),nn.ReLU(),nn.Dropout(self.dropout)]
                size = self.width
            self.net = nn.Sequential(*layers,nn.Linear(size,2))
        opt = torch.optim.AdamW(self.net.parameters(),lr=self.lr,weight_decay=3e-4)
        self.net.train()
        for _ in range(self.epochs):
            for ids in torch.randperm(len(x)).split(256):
                opt.zero_grad(set_to_none=True)
                logits = self.net(x[ids]).reshape(len(ids),-1,2)
                truth = labels[ids,None,None].expand(-1,logits.shape[1],1)
                logp = logits.log_softmax(-1).gather(-1,truth)
                loss = -logp.mean() if self.q is None else -torch.expm1(self.q*logp).mean()/self.q
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict_proba(self,X):
        import torch
        with torch.inference_mode():
            xs = torch.tensor(X,dtype=torch.float32).split(512)
            return torch.cat([self.net(x).reshape(len(x),-1,2).softmax(-1).mean(1)
                              for x in xs]).numpy()

    def predict(self,X):
        return self.predict_proba(X).argmax(1)


DEEP = dict(n_hidden=[50,100,150],n_layers=[2,3,5],lam=[.001,.01,.1,1.],
            k=[3,9,25,50],sigma_scale=[.5,1.,1.5,2.],alpha=[0.,.5,.65,.75,.9,1.])
NN = dict(width=[64,128],depth=[2,3],dropout=[0.,.1,.25],lr=[.001,.002,.005],epochs=[20,40])
FINE = [0.,.5,.55,.60,.65,.70,.75,.80,.85,.90,1.]
ADDED = {
    "Ensemble-RWIFRVFL": (lambda **p: EnsembleRWIFRVFL(n_estimators=10,n_jobs=1,
                            k_values=(3,9,25,50),**p),
                            {k:DEEP[k] for k in ("n_hidden","lam","alpha")}),
    "edRWIFRVFL-AE": (AEEnsembleRWIFRVFL,dict(DEEP,n_code=[16,32],lam_ae=[.01,.1])),
    "edRWIFRVFL-CNN1D": (lambda **p: CNNEnsembleRWIFRVFL(batch_size=256,**p),
                        dict(DEEP,n_layers=[2,3],epochs=[8,16],n_filters=[2,4])),
    "kNN-RVFL": (MajorityRVFL,dict(M.RVFL_SPACE,k=[3,9,25,49])),
    "IF-edRVFL-repro": (IFDeep,dict(M.ED_SPACE,sigma=[.25,.5,1.,2.,4.,8.],radius=[.1,.5,1.])),
    "TabM": (lambda **p: Neural("TabM",**p),NN),
    "MLP-GCE": (lambda **p: Neural("MLP-GCE",**p),dict(NN,q=[.3,.5,.7,.9])),
    "RW-keep-target": (lambda **p: Ablation(rule="keep",**p),M.RW_SPACE),
    "RW-unscaled": (lambda **p: Ablation(rule="unscaled",**p),M.RW_SPACE),
    "RW-fine": (core.RWIFRVFL,dict(M.RW_SPACE,alpha=FINE)),
}
_original_configs = M.configs


def configs(name,n=30,seed=42):
    if name!="RW-fine":
        return _original_configs(name,n,seed)
    # A complete pass over all trust levels before starting the next pass.
    rng=np.random.default_rng(seed)
    order=np.concatenate([rng.permutation(FINE) for _ in range(3)])
    base=_original_configs(name,n,seed)
    return [dict(p,alpha=float(a)) for p,a in zip(base,order)]


def register():
    M.REGISTRY.update(ADDED)
    M.configs=configs
    # Fail on any inner-fit error, just like the Phase 1 models.
    for name in ADDED:
        if name not in M.PHASE1_MODELS:
            M.PHASE1_MODELS.append(name)
