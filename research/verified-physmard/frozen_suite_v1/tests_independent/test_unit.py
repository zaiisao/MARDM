import numpy as np
import torch as t
import pytest
import physmard_contract as sut
from oracles.reference import *
from fixtures.synthetic import G,S,feet
T=lambda x:t.as_tensor(x,dtype=t.float64)
I=lambda x:t.as_tensor(x,dtype=t.long)
def eq(a,b): np.testing.assert_allclose(t.as_tensor(a).detach().cpu().numpy(),b,atol=1e-9,rtol=1e-7)
def test_kin():
 x=np.random.default_rng(42).normal(size=(2,5,67))*.1; x[0,0,0]=-np.pi/4; x[0,0,1:3]=[.05,0]; m=np.linspace(-.2,.2,67); sd=np.linspace(.5,2,67); y=sut.recover_world(T((x-m)/sd),I([5,3]),T(m),T(sd)); eq(y[0],world(x[0])); eq(y[1,:3],world(x[1,:3])); a,b,side=sut.split_feet(y); eq(a,y[:,:,[7,8]].permute(0,2,1,3)); eq(b,y[:,:,[10,11]].permute(0,2,1,3)); eq(side,[0,1,0,1])
def test_sem():
 eq(sut.support_indices(I(range(7))),SUP); eq(sut.velocity_regimes(I(range(7))[:,None],I(range(7))[None,:]),TABLE)
 for i,j in itertools.product(range(7),repeat=2): assert sut.velocity_regime_scalar(i,j)==TABLE[i,j]
def test_geo():
 a,b=feet(); d,n,l,p=sut.foot_frame(T(a),T(b));
 for actual,expected in zip((d,n,l,p),frame(a,b)): eq(actual,expected)
 eq(sut.support_points(T(a[None]),T(b[None]),T(G[None])),support(a,b,G)[None]); g=G.copy(); g[1]=-.3; eq(sut.flat_pitch(T(g[None])),[flat(g)])
@pytest.mark.parametrize('F',[1,2,3])
def test_obs(F):
 a,b=feet(); a=a[:F]; b=b[:F]; n,e,*_=obs(a,b,G,S); actual=sut.observation_scores(T(a[None]),T(b[None]),T(G[None]),I([F]),{k:T(v) for k,v in S.items()}); eq(actual[0],n[None]); eq(actual[1],e[None])
def test_kl_draw():
 r=np.random.default_rng(17); q=r.normal(size=(3,6)); p=r.normal(size=(3,6)); L=np.tril(r.normal(size=(3,6,6))*.2)+np.eye(6); M=np.tril(r.normal(size=(3,6,6))*.2)+np.eye(6); e=r.normal(size=(3,6)); eq(sut.gaussian_kl(T(q),T(L),T(p),T(M)),[kl(*v) for v in zip(q,L,p,M)]); eq(sut.geometry_draw(T(q),T(L),T(e)),q+np.einsum('hij,hj->hi',L,e))
@pytest.mark.parametrize('K,F',[(2,1),(2,2),(3,3),(7,4)])
def test_chain(K,F):
 r=np.random.default_rng(22); i=r.normal(size=(3,K)); n=r.normal(size=(3,F,K))-1000; e=r.normal(size=(3,F-1,K,K)); lengths=[F,max(1,F-1),1]; refs=[enumerate_chain(i[h],n[h,:l],e[h,:l-1]) for h,l in enumerate(lengths)]; nt=T(n).requires_grad_(); et=T(e).requires_grad_(); args=(T(i),nt,et,I(lengths)); z=sut.log_partition(*args); eq(z,[v[0] for v in refs]); eq(sut.log_partition(*args,method='scan'),[v[0] for v in refs]); g,x,z2=sut.chain_marginals(*args); eq(z2,[v[0] for v in refs]); z.sum().backward();
 for h,l in enumerate(lengths):
  eq(g[h,:l],refs[h][1]); eq(x[h,:l-1],refs[h][2]); eq(nt.grad[h,:l],refs[h][1]); eq(nt.grad[h,l:],np.zeros_like(n[h,l:]));
  if F>1: eq(et.grad[h,:l-1],refs[h][2]); eq(et.grad[h,l-1:],np.zeros_like(e[h,l-1:]))
def test_diff():
 b=betas(50); eq(sut.cosine_betas(),b); z=np.array([[.2,-.5],[1.,2.],[-.1,.4]]); e=z[::-1].copy(); ts=np.array([0,1,49]); ab=np.cumprod(1-b)[ts,None]; noisy=np.sqrt(ab)*z+np.sqrt(1-ab)*e; eq(sut.q_sample(T(z),I(ts),T(e),T(b)),noisy); pred=z+.2; eq(sut.token_vlb(T(z),T(noisy),T(pred),I(ts),T(b)),[vlb(x,y,b,k) for x,y,k in zip(z,pred,ts)])
def test_reduce():
 v=T([2,6,4,8,10,12,14,16])/50; total,seq=sut.reduce_vlb(v,I([0,0,1,1,1,1,1,1]),2,2,50); eq(total,18); eq(seq,[4,32])
@pytest.mark.parametrize('arm,expected,grad',[('J0',3,[1,0,0,0]),('J1',8,[1,1,0,0]),('J2',7,[1,0,-1,1]),('J3',12,[1,1,-1,1])])
def test_compose(arm,expected,grad):
 a=[T(v).requires_grad_() for v in [3,5,7,11]]; y=sut.compose(arm,*a); eq(y,expected); g=t.autograd.grad(y,a,allow_unused=True); eq([0 if v is None else v.item() for v in g],grad)
def test_ffbs():
 i=np.log([.6,.4]); n=np.log([[1.,2.],[3.,1.]]); e=np.log([[[.7,.6],[.6,.8]]]); z,g,x,p,w=enumerate_chain(i,n,e); args=(T(i[None]),T(n[None]),T(e[None]),I([2])); draws=sut.sample_paths(*args,20000,t.Generator().manual_seed(731)); assert draws.shape==(20000,1,2); eq(draws,sut.sample_paths(*args,20000,t.Generator().manual_seed(731))); d=draws[:,0].numpy(); counts=np.array([(d==v).all(1).sum() for v in p]); assert counts.sum()==20000; assert np.all(abs(counts-20000*w)<=5*np.sqrt(20000*w*(1-w)))
def test_weak_counts():
 p=I([[0,1,1],[2,0,6]]); a,b=sut.fit_weak_counts(p,I([3,2]),K=7); ini=np.ones(7); ini[[0,2]]+=1; tr=np.ones((7,7)); tr[0,1]+=1; tr[1,1]+=1; tr[2,0]+=1; eq(a,np.log(ini/ini.sum())); eq(b,np.log(tr/tr.sum(1,keepdims=True)))
def test_distill():
 i=np.log([.6,.4]); n=np.log([[1.,2.],[3.,1.]]); e=np.log([[[.7,.6],[.6,.8]]]); _,g,x,p,w=enumerate_chain(i,n,e); si=np.log([.3,.7]); se=np.log([[[.2,.8],[.9,.1]]]); gt=T(g[None]).requires_grad_(); xt=T(x[None]).requires_grad_(); st=T(si[None]).requires_grad_(); et=T(se[None]).requires_grad_(); y=sut.distill_loss(gt,xt,st,et,I([2])); eq(y,-sum(v*(si[k[0]]+se[0,k[0],k[1]]) for k,v in zip(p,w))); grads=t.autograd.grad(y,(gt,xt,st,et),allow_unused=True); assert all(v is None or not v.any() for v in grads[:2]); eq(grads[2],-g[None,0]); eq(grads[3],-x[None])
def test_features():
 a,b=feet(); d,n,l,p=frame(a,b); v=np.diff(a[:,[0,2]],axis=0)/.05; f=np.concatenate([a,b,d,n,p[:,None],np.vstack([v[0],v])],1); m=np.arange(15)*.01; sd=np.linspace(.5,2,15); actual,mask=sut.geometry_features(T(a[None]),T(b[None]),I([3]),T(m),T(sd)); eq(actual,(f[None]-m)/sd); eq(mask,[[1,1,1]])
def test_scales():
 keys=list(S)[:7]+['slide_increment','free_increment']; raw={k:T(.3).requires_grad_() for k in keys}; s=sut.scale_transform(raw); v=np.logaddexp(0,.3)+.0001
 for k in keys[:7]: eq(s[k],.3 if k=='other_pitch_mean' else v)
 eq(s['slide_speed_sd'],2*v); eq(s['free_speed_sd'],3*v); sum(s.values()).backward(); assert all(x.grad is not None and x.grad>0 for x in raw.values())
def test_physics():
 a,b=feet(); j=np.zeros((1,3,22,3)); j[0,:,7]=a; j[0,:,10]=b; j[0,:,8]=a+[.2,.03,0]; j[0,:,11]=b+[.2,.03,0]; paths=np.array([[[1,1,5],[0,3,4]]]); expected=np.zeros(6)
 for u,(ai,bi) in enumerate([(7,10),(8,11)]):
  n,e,parts,ss,vs=obs(j[0,:,ai],j[0,:,bi],G,S); p=paths[0,u]; expected[:2]+=ss[np.arange(3),p].sum(0); expected[2]+=vs[np.arange(2),p[:-1],p[1:]].sum(); expected[3:5]+=parts[np.arange(3),p].sum(0); expected[5]-=e[np.arange(2),p[:-1],p[1:]].sum()
 jt=T(j).requires_grad_(); gt=T(np.tile(G,(1,2,1))).requires_grad_(); scales={k:T(v).requires_grad_() for k,v in S.items()}; out=sut.physics_from_joints(jt,gt,I(paths),I([3]),scales); keys=['height_ss','pitch_ss','velocity_ss','height_nll','pitch_nll','velocity_nll'];
 for k,v in zip(keys,expected): eq(out[k],[v])
 loss=sum(out[k].sum() for k in keys[3:]); grads=t.autograd.grad(loss,[jt,gt,*scales.values()],allow_unused=True); assert grads[0].abs().sum()>0; assert all(v is None or not v.any() for v in grads[1:])
def test_proxy():
 b=T([.1,.2]); w=T(.2).requires_grad_(); calls=[]
 def model(z,step,condition):
  calls.append(step); return w*z+.3*step+.1
 z=T([1.2]); y=sut.ddim_two_call(z,I([1]),None,model,b); c=np.sqrt(.9)-np.sqrt(.1)*np.sqrt(.72)/np.sqrt(.28); d=np.sqrt(.1)*1.2/np.sqrt(.28); jump=c*.64+d; eq(y,[.2*jump+.1]); eq(t.autograd.grad(y.sum(),w)[0],jump+.2*c*1.2); assert len(calls)==2
