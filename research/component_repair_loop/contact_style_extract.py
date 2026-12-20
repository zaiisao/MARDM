"""Extract a fresh posterior-path panel and text-shuffled prior controls."""
from common import *
from cv_stats import sample_chain
from diagnostics.components import text_encoder,encode
@torch.inference_mode()
def main():
 if (STORE/'contact_confirmation_I.npz').exists():return
 d=device();post=baseline.models(d,generator=False);clip=text_encoder(d)
 rows=read(HERE/'manifests/physical_confirmation_I.json')['rows']
 captions=[r['caption'] for r in rows];shuffled=captions[1:]+captions[:1]
 rng=torch.Generator().manual_seed(2026122003)
 arr={k:[] for k in ('paths','lengths','edges','init','shuffled_edges','shuffled_init')}
 folder=STORE/'contact_style_I_batches';folder.mkdir(exist_ok=True)
 for start in range(0,len(rows),4):
  file=folder/f'{start:04d}.npz'
  if file.exists():
   with np.load(file) as saved:
    for k in arr:arr[k].append(saved[k])
   continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  txt=encode(clip,captions[start:start+len(rr)],d).repeat_interleave(2,0)
  bad=encode(clip,shuffled[start:start+len(rr)],d).repeat_interleave(2,0)
  g,_=post.geometry_encoder(a,t,fl,side);frame,vel=post.compatibility(a,t,g,fl)
  ini,edge=post.contact_prior(txt,g,side,196);bi,be=post.contact_prior(bad,g,side,196)
  # Separate seed per batch makes interrupted extraction reproducible.
  rng.manual_seed(2026122003+start)
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,rng)[0].reshape(len(rr),2,196)
  v=dict(paths=st.numpy(),lengths=l.cpu().numpy(),edges=edge.cpu().numpy().reshape(len(rr),2,195,7,7),
   init=ini.cpu().numpy().reshape(len(rr),2,7),shuffled_edges=be.cpu().numpy().reshape(len(rr),2,195,7,7),
   shuffled_init=bi.cpu().numpy().reshape(len(rr),2,7))
  np.savez_compressed(file,**v)
  for k in arr:arr[k].append(v[k])
  print(start+len(rr),'/',len(rows),flush=True)
 np.savez_compressed(STORE/'contact_confirmation_I.npz',**{k:np.concatenate(v) for k,v in arr.items()})
if __name__=='__main__':main()
