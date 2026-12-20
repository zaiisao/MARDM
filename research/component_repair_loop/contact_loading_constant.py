"""Fit a constant binary odds ratio while fixing calibrated marginals."""
from common import *
from contact_loading_markov import log_binary_odds,pair_tables,main
from contact_loading_readout import features
from scipy.special import expit
from scipy.optimize import minimize
import argparse

def fit():
 torch.set_num_threads(2)
 z=dict(np.load(STORE/'sensor_train.npz'));w=read(HERE/'repairs/contact_loading_v1.json');f=features(z)
 p=torch.tensor(expit(((f-np.array(w['mean']))/np.array(w['scale']))@np.array(w['coef'])+w['intercept'])
  .clip(1e-5,1-1e-5),dtype=torch.double).reshape(-1,40)
 a,b,c,d=[torch.tensor(z[k],dtype=torch.double).flatten(0,1) for k in ('init','frame','prior','velocity')]
 odds=torch.ones((len(a),39),dtype=torch.double);y=torch.tensor(z['truth']).reshape(-1,40).long()
 ix=torch.arange(len(y))[:,None];tt=torch.arange(39)[None,:]
 def objective(v):
  table=pair_tables(p[:,:-1],p[:,1:],odds*float(v[0]))
  joint=table[ix,tt,y[:,:-1],y[:,1:]]
  x=table[...,1,1]
  dx=1/(1/x+1/table[...,0,0]+1/table[...,0,1]+1/table[...,1,0])
  sign=torch.where(y[:,:-1]==y[:,1:],1.,-1.)
  loss=-joint.log().mean()
  grad=-(sign*dx*odds/joint).mean()
  return float(loss),np.array([float(grad)])
 result=minimize(objective,np.array([0.]),jac=True,method='BFGS',options={'maxiter':50,'gtol':1e-7})
 weight=float(result.x[0])
 dump(STORE/'contact_loading_constant_weight.json',dict(weight=weight))
 dump(HERE/'results/contact_loading_constant_fit.json',dict(weight=weight,loss=float(result.fun),
  converged=bool(result.success),message=str(result.message),scope='Official train only, fixed calibrated unary marginals.'))
 print('weight',weight,result.message,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','development','confirmation']);a=p.parse_args()
 if a.stage=='fit':fit()
 else:
  weight=read(STORE/'contact_loading_constant_weight.json')['weight']
  main(a.stage,weight,'constant_calibrated',constant=True)
