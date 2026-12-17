import numpy as np
import itertools, math
TABLE=np.array([[0,0,0,0,0,0,0],[0,1,2,0,0,0,0],[0,2,2,0,0,0,0],[0,0,0,1,2,0,0],[0,0,0,2,2,0,0],[0,0,0,0,0,1,2],[0,0,0,0,0,2,2]])
SUP=np.array([1,1,1,1,1,2,2])
def world(x):
 out=np.zeros((len(x),22,3)); theta=0.; root=np.zeros(3)
 for t,row in enumerate(x):
  c,s=np.cos(theta),np.sin(theta); R=np.array([[c,0,s],[0,1,0],[-s,0,c]])
  out[t,0]=[root[0],row[3],root[2]]; out[t,1:]=row[4:].reshape(21,3)@R.T+root
  theta-=2*row[0]; c,s=np.cos(theta),np.sin(theta); root+=np.array([c*row[1]+s*row[2],0,-s*row[1]+c*row[2]])
 return out
def frame(a,b):
 l=np.linalg.norm(b-a,axis=-1); d=(b-a)/l[...,None]; n=np.array([0.,1.,0.])-d[...,1,None]*d; n/=np.linalg.norm(n,axis=-1)[...,None]; return d,n,l,np.arcsin(d[...,1])
def support(a,b,g):
 d,n,l,p=frame(a,b); return a[...,None,:]+l[...,None,None]*(g[::2][None,:,None]*d[:,None,:]+g[1::2][None,:,None]*n[:,None,:])
def flat(g): return np.arctan(-(g[1]-g[3])/(g[0]-g[2]))
def nll(x,m,s): return .5*((x-m)/s)**2+np.log(s)+.5*np.log(2*np.pi)
def obs(a,b,g,s,ground=0):
 p=support(a,b,g); pitch=frame(a,b)[3]; F=len(a); node=np.empty((F,7)); edge=np.empty((F-1,7,7)); parts=np.empty((F,7,2)); ss=np.empty_like(parts); vs=np.empty_like(edge)
 for j in range(7):
  h=p[:,SUP[j],1]-ground; hm=s['air_height_mean'] if j==0 else 0; hs=s['air_height_sd'] if j==0 else s['contact_height_sd']; pm=flat(g) if j in (1,2) else s['other_pitch_mean']; ps=s['flat_pitch_sd'] if j in (1,2) else s['other_pitch_sd']; parts[:,j]=np.stack([nll(h,hm,hs),nll(pitch,pm,ps)],-1); ss[:,j]=np.stack([((h-hm)/hs)**2,((pitch-pm)/ps)**2],-1); node[:,j]=-parts[:,j].sum(-1)
  v=np.diff(p[:,SUP[j]][:,[0,2]],axis=0)/.05
  for i in range(7):
   sd=s[['free_speed_sd','stick_speed_sd','slide_speed_sd'][TABLE[i,j]]]; edge[:,i,j]=-nll(v,0,sd).sum(-1); vs[:,i,j]=((v/sd)**2).sum(-1)
 return node,edge,parts,ss,vs
def enumerate_chain(init,node,edge):
 F,K=node.shape; paths=np.array(list(itertools.product(range(K),repeat=F))); scores=np.array([init[p[0]]+sum(node[t,k] for t,k in enumerate(p))+sum(edge[t,p[t],p[t+1]] for t in range(F-1)) for p in paths]); z=np.logaddexp.reduce(scores); w=np.exp(scores-z); gamma=np.zeros_like(node); xi=np.zeros_like(edge)
 for p,v in zip(paths,w):
  for t,k in enumerate(p): gamma[t,k]+=v
  for t in range(F-1): xi[t,p[t],p[t+1]]+=v
 return z,gamma,xi,paths,w
def kl(q,L,p,M):
 S=L@L.T; T=M@M.T; d=q-p; return .5*(np.trace(np.linalg.solve(T,S))+d@np.linalg.solve(T,d)-len(d)+np.linalg.slogdet(T)[1]-np.linalg.slogdet(S)[1])
def betas(n):
 f=np.cos((np.arange(n+1)/n+.008)/1.008*np.pi/2)**2; return np.minimum(1-f[1:]/f[:-1],.999)
def posterior(b,t):
 a=1-b; ab=np.cumprod(a); prev=1 if t==0 else ab[t-1]; return np.sqrt(prev)*b[t]/(1-ab[t]),np.sqrt(a[t])*(1-prev)/(1-ab[t]),b[t]*(1-prev)/(1-ab[t])
def vlb(z,p,b,t):
 c,_,v=posterior(b,t); return nll(z,p,np.sqrt(posterior(b,1)[2])).sum() if t==0 else .5*c*c*((z-p)**2).sum()/v
