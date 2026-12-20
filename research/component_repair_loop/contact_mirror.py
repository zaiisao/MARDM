"""Test a normalized left-right symmetry mixture for the contact prior."""
from common import *
from diagnostics.components import text_encoder,encode
from cv_stats import sample_chain
from contact_prior import stats
import re
PAT=re.compile(r'\b(left|right)\b',re.I)
def mirror(text):
 return PAT.sub(lambda m:'right' if m.group().lower()=='left' else 'left',text.lower())

def logp(init,edge,path,lengths):
 b,t=path.shape;ii=torch.arange(b)
 out=init[ii,path[:,0]]
 for i in range(1,t):
  out=out+edge[ii,i-1,path[:,i-1],path[:,i]]*(lengths>i)
 return out

@torch.no_grad()
def main():
 torch.set_num_threads(2);torch.manual_seed(20261228)
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 keep=[i for i,r in enumerate(rows) if PAT.search(r['caption']) and not re.search(r'clockwise|anticlockwise',r['caption'],re.I)]
 geo=dict(np.load(STORE/'geometry_development.npz'));old=dict(np.load(STORE/'contact_development.npz'))
 post=baseline.models(torch.device('cpu'),generator=False);clip=text_encoder(torch.device('cpu'))
 records=[]
 for i in range(0,len(keep),4):
  ids=keep[i:i+4];rr=[rows[k] for k in ids]
  caps=[r['caption'].lower() for r in rr];mc=[mirror(c) for c in caps]
  assert all(mirror(mirror(c))==c for c in caps)
  txt=encode(clip,mc,torch.device('cpu')).repeat_interleave(2,0)
  ot=torch.tensor(geo['text'].reshape(-1,2,512)[ids]).reshape(-1,512)
  g=torch.tensor(geo['qm'].reshape(-1,2,6)[ids]);side=torch.arange(2).repeat(len(ids))
  path=torch.tensor(old['paths'][ids]);length=torch.tensor(old['lengths'][ids]);ll=length.repeat_interleave(2)
  ia=torch.tensor(old['init'][ids]).reshape(-1,7);ea=torch.tensor(old['edges'][ids]).reshape(-1,195,7,7)
  ib,eb=post.contact_prior(txt,g.flip(1).reshape(-1,6),side,196)
  ic,ec=post.contact_prior(txt,g.reshape(-1,6),side,196)
  id_,ed=post.contact_prior(ot,g.flip(1).reshape(-1,6),side,196)
  # Put mirrored-foot distributions into the original foot order.
  ib=ib.reshape(-1,2,7).flip(1).reshape(-1,7)
  eb=eb.reshape(-1,2,195,7,7).flip(1).reshape(-1,195,7,7)
  id_=id_.reshape(-1,2,7).flip(1).reshape(-1,7)
  ed=ed.reshape(-1,2,195,7,7).flip(1).reshape(-1,195,7,7)
  flat=path.reshape(-1,196)
  a=logp(ia,ea,flat,ll).reshape(-1,2).sum(1)/(2*length)
  b=logp(ib,eb,flat,ll).reshape(-1,2).sum(1)/(2*length)
  c=logp(ic,ec,flat,ll).reshape(-1,2).sum(1)/(2*length)
  d=logp(id_,ed,flat,ll).reshape(-1,2).sum(1)/(2*length)
  # Mixture is over complete paths, so combine before dividing by length.
  norm=2*length
  sym=torch.logaddexp(a*norm,b*norm)/norm-np.log(2)/norm
  sym_cf=torch.logaddexp(c*norm,d*norm)/norm-np.log(2)/norm
  rng=torch.Generator().manual_seed(2026122800+i)
  z=torch.zeros(len(flat),196,7)
  sa=sample_chain(ia,z,ea,ll,8,rng).reshape(8,-1,2,196).numpy()
  sb=sample_chain(ib,z,eb,ll,8,rng).reshape(8,-1,2,196).numpy()
  choose=torch.rand(8,len(ids),generator=rng).numpy()<.5
  ss=np.where(choose[:,:,None,None],sa,sb)
  for j,r in enumerate(rr):
   n=int(length[j]);target=stats(path[j].numpy(),n)
   sa_stats=[stats(v,n) for v in sa[:,j]]
   ss_stats=[stats(v,n) for v in ss[:,j]]
   def discrepancy(samples,k):return abs(np.mean([v[k] for v in samples])-target[k])
   records.append(dict(id=r['source_id'],score_gain=float(sym[j]-a[j]),
    original_text_advantage=float(a[j]-c[j]),symmetric_text_advantage=float(sym[j]-sym_cf[j]),
    **{k:float(discrepancy(ss_stats,k)-discrepancy(sa_stats,k)) for k in target}))
 keys=tuple(k for k in records[0] if k!='id')
 out=dict(n=len(records),metrics={k:ci([r[k] for r in records]) for k in keys},
  scope='Explicit left/right captions excluding clockwise. Exact complete-path mixture of original and mirrored prior. Fixed inferred paths, eight prior draws per source. Negative discrepancy changes improve. No independent contact truth.')
 m=out['metrics'];out['gate_pass']=bool(m['score_gain']['ci95'][0]>0 and m['symmetric_text_advantage']['ci95'][0]>0
  and m['alternation']['mean']<=0 and m['left']['mean']<=0 and m['right']['mean']<=0)
 dump(STORE/'contact_mirror_cases.json',records);dump(HERE/'results/contact_mirror.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
