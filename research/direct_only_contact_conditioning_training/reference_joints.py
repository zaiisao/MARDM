"""Recover missing MAR-only joint arrays with the saved evaluation streams."""
from research.direct_denoiser_contact_conditioning.evaluate import *
from research.direct_only_contact_conditioning_training.train import STORE,HERE,SOURCE_STORE
import json
@torch.no_grad()
def main():
    torch.set_num_threads(2);seed(2026122104);d='cuda:0'
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    adapter=Adapter(va,emb,teacher,ae,mu,sd,d)
    # Original step-10k model with zero projection and MAR contact active.
    m=model_at(0,d)
    rows=json.loads((HERE/'panel_manifest.json').read_text())['rows']
    dest=STORE/'mar_only';dest.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(rows),4):
        rr=rows[start:start+4]
        z,l,txt,g,st,raw,lens=adapter.batch([tuple(r['entry']) for r in rr],seed_value=90017)
        torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
        priorities=torch.rand(len(l),z.shape[-1],device=d)
        lat=m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=priorities)
        ww=world(decode(ae,lat.transpose(1,2),l),mu,sd).cpu().numpy()
        out=dest/f'step_00000_{start:03d}.npz'
        old=SOURCE_STORE/'generation'/out.name
        if old.exists():
            err=float(np.max(np.abs(np.load(old)['world']-ww)))
            if err>1e-6:raise RuntimeError(f'MAR-only parity {start}: {err}')
        np.savez_compressed(out,world=ww,states=st.cpu().numpy(),lengths=lens.cpu().numpy())
        print('MAR-only joint reference',start,flush=True)
if __name__=='__main__':main()
