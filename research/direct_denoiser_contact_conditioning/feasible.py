"""Supplementary feasible-plan test using reversed and mirrored recorded witnesses."""
from research.direct_denoiser_contact_conditioning.evaluate import *
from research.full_dataset_contact_diffusion_recovery.evaluate import PAT
import re
@torch.no_grad()
def main(step):
    torch.set_num_threads(2);d='cuda:0';seed(2026122104)
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    a=Adapter(va,emb,teacher,ae,mu,sd,d);m=model_at(step,d)
    rows=json.loads((HERE/'panel_manifest.json').read_text())['rows']
    ids=[];used=set()
    for pat in PAT:
        k=0
        for i,r in enumerate(rows):
            if i not in used and re.search(pat,r['caption'],re.I):
                ids.append(i);used.add(i);k+=1
                if k==2:break
    out=[]
    for start in range(0,len(ids),4):
        rr=[rows[i] for i in ids[start:start+4]]
        z,l,txt,g,st,raw,lens=a.batch([tuple(r['entry']) for r in rr],seed_value=90017+start)
        rev=st.clone()
        for j,L in enumerate(lens.tolist()):rev[j,:,:L]=st[j,:,:L].flip(-1)
        pp=dict(correct=st,reversed=rev,mirrored=st.flip(1))
        ww={}
        for name,ss in pp.items():
            torch.manual_seed(91000+start);torch.cuda.manual_seed_all(91000+start)
            priorities=torch.rand(len(l),int(l.max()),device=d)
            lat=m.generate(txt,l,18,1.,geometry=g,contact_states=ss,initial_priorities=priorities)
            ww[name]=world(decode(ae,lat.transpose(1,2),l),mu,sd)
        for name in ('reversed','mirrored'):
            for j,L in enumerate(lens.tolist()):
                response=direction(ww['correct'][j,:L],ww[name][j,:L],g[j],st[j,:,:L],pp[name][j,:,:L])
                out.append(dict(source=rr[j]['source'],mode=name,directional=response))
        print('feasible',step,start,flush=True)
    dump(HERE/f'feasible_{step:05d}.json',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,required=True);main(p.parse_args().step)
