"""CPU NumPy-only independent numerical checks; does not execute torch kernels."""
import ast
import itertools
import math
from pathlib import Path
import types
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

def extract(path, names, env):
    tree = ast.parse((ROOT/path).read_text())
    subset = ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)
                              and n.name in names],type_ignores=[])
    exec(compile(subset,str(path),'exec'),env)
    return env

def main():
    env = extract('diffusions/diffusion/gaussian_diffusion.py',
                  {'get_named_beta_schedule','betas_for_alpha_bar'},dict(np=np,math=math))
    beta = env['get_named_beta_schedule']('cosine',50)
    a = 1-beta
    ab = np.cumprod(a)
    prev = np.r_[1.,ab[:-1]]
    postvar = beta*(1-prev)/(1-ab)
    var = np.r_[postvar[1],postvar[1:]]
    c1 = beta*np.sqrt(prev)/(1-ab)
    c2 = (1-prev)*np.sqrt(a)/(1-ab)
    w = c1**2/(2*var)
    rng = np.random.default_rng(3407)
    x, pred, xt = rng.normal(size=(3,50,512))
    qmean = c1[:,None]*x+c2[:,None]*xt
    pmean = c1[:,None]*pred+c2[:,None]*xt
    direct = .5*((qmean-pmean)**2/var[:,None]).sum(-1)
    direct[0] = .5*(512*np.log(2*np.pi*var[0])+((x[0]-pmean[0])**2).sum()/var[0])
    reduced = w*((x-pred)**2).sum(-1)
    reduced[0] += .5*512*np.log(2*np.pi*var[0])
    np.testing.assert_allclose(direct,reduced,rtol=1e-12,atol=1e-8)
    # Uniform index correction exactly recovers the timestep sum in expectation.
    np.testing.assert_allclose((50*direct).mean(),direct.sum(),rtol=1e-14)
    print('VLB 50/50 coefficient identity PASS; max absolute difference',np.max(abs(direct-reduced)))
    print('Endpoint weight',w[0],'; t25 weight',w[25],'; first-five share',w[:5].sum()/w.sum())
    # Actual source scalar implementation, not torch tensor implementation.
    sem = extract('models/foot_contact/semantics.py',{'classify_contact_transitions'},
                  dict(torch=types.SimpleNamespace(is_tensor=lambda v:False),STICK=0,SLIDE=1,FREE=2))
    actual = np.array([[sem['classify_contact_transitions'](i,j) for j in range(7)] for i in range(7)])
    expected = np.full((7,7),2)
    for k in (1,3,5):
        expected[k:k+2,k:k+2]=1
        expected[k,k]=0
    np.testing.assert_array_equal(actual,expected)
    print('Actual scalar 49/49 transition cases PASS; stick/slide/free',
          np.bincount(actual.flatten()).tolist())
    # Actual archived NumPy posterior sampler vs exhaustive enumeration.
    post = extract('research/physics_ready_contract/historical_sampling.py',{'posterior_logs'},dict(np=np))
    maxerr = 0.
    for length in (1,2,3,4):
        ini = rng.normal(size=(1,7))
        frames = rng.normal(size=(1,4,7))
        edges = rng.normal(size=(1,3,7,7))
        g,xi,*_ = post['posterior_logs'](ini,frames,edges,np.array([length]))
        paths = list(itertools.product(range(7),repeat=length))
        lp = np.array([ini[0,p[0]]+sum(frames[0,i,k] for i,k in enumerate(p))
                    +sum(edges[0,i,p[i],p[i+1]] for i in range(length-1)) for p in paths])
        prob = np.exp(lp-np.logaddexp.reduce(lp))
        exact = np.zeros((length,7))
        exact_edge = np.zeros((length-1,7,7))
        for p,v in zip(paths,prob):
            for i,k in enumerate(p): exact[i,k]+=v
            for i in range(length-1): exact_edge[i,p[i],p[i+1]]+=v
        np.testing.assert_allclose(g[0,:length],exact,atol=1e-12)
        np.testing.assert_allclose(xi[0,:length-1],exact_edge,atol=1e-12)
        assert not xi[0,length-1:].any()
        maxerr=max(maxerr,float(np.max(abs(g[0,:length]-exact))))
    print('Actual historical NumPy posterior vs enumeration lengths 1–4 PASS; max node difference',maxerr)
    # Per-sequence sums then replica/batch means, not per-valid-frame means.
    pairs=np.array([0,0,1,0,0,1])
    terms=np.array([1.,2.,7.,4.,5.,10.])
    sum_per_seq=np.bincount(pairs,weights=terms)/2
    np.testing.assert_allclose(sum_per_seq,[6.,8.5])
    assert sum_per_seq.mean()==7.25
    print('Replica/sequence sum arithmetic PASS; result',sum_per_seq.mean())

if __name__ == '__main__':
    main()
