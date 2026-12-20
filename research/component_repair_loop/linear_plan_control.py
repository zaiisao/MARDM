"""Learn a minimal antisymmetric plan-to-latent map on screened pairs."""
from common import *
import argparse
def tensors(split):
 z=dict(np.load(STORE/f'paired_local_{split}.npz'))
 n=len(z['indices'])
 # [source, variant, foot, token, frame, state]
 st=torch.tensor(z['states']).reshape(n,2,2,49,4)
 one=torch.nn.functional.one_hot(st,7).permute(0,1,3,2,4,5).reshape(n,2,49,56).double()
 mask=torch.tensor(z['mask']).bool()
 target=torch.tensor(z['targets']).double()
 return one[:,1]-one[:,0],target[:,1]-target[:,0],mask,z['indices']
def main():
 x,y,m,ids=tensors('train')
 a=x[m];b=y[m]
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[-1],dtype=a.dtype),a.T@b)
 torch.save(w,STORE/'linear_plan_control.pt')
 out={}
 for split in ('train','development'):
  x,y,m,ids=tensors(split);pred=x@w;rows=[]
  for i in range(len(ids)):
   q=y[i,m[i]];p=pred[i,m[i]];unchanged=x[i,m[i]].abs().sum(-1)==0
   den=q.square().sum().clamp_min(1e-12)
   rows.append(dict(mse=float((p-q).square().mean()),zero_mse=float(q.square().mean()),
    gain=float((p*q).sum()/den),cosine=float(torch.nn.functional.cosine_similarity(p.flatten(),q.flatten(),dim=0)),
    unchanged_energy=float(q[unchanged].square().sum()/den)))
  out[split]={k:ci([r[k] for r in rows]) for k in rows[0]}
  out[split]['mse_change']=ci([r['mse']-r['zero_mse'] for r in rows])
  dump(STORE/f'linear_plan_{split}_cases.json',dict(indices=ids.tolist(),metrics=rows))
 result=dict(metrics=out,fit='Ridge 1, no intercept, antisymmetric 56D ordered state difference to 512D latent difference',
  sha256=sha(STORE/'linear_plan_control.pt'),scope='Oracle target midpoint is supplied for interpretation only. This fits differences, not complete motion.')
 dump(HERE/'results/linear_plan_control.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
