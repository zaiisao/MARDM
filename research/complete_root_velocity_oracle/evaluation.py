"""Paired velocity-conditioned native and enforced generation."""
import gzip,json
from pathlib import Path
import torch
from models.derived_nll import derived_nll
from models.root_velocity_oracle import enforce_root_velocity,root_velocity
from research.complete_root_velocity_oracle.common import panel_batches,extra_measure
from utils.motion_process import recover_from_ric

@torch.no_grad()
def evaluate(s,val,semantic,path,store):
    path=Path(path);store=Path(store);store.mkdir(parents=True,exist_ok=True)
    was=s.m.training;s.m.eval();rows=[];teacher=[];maxerr=0.
    sc={k:float(v) for k,v in s.teacher.scales().items()}
    with torch.random.fork_rng(devices=[s.d.index]):
        for start,batch,_,raw,ref,lens,st,v,txt,g in panel_batches(s,val):
            l=lens//4;T=int(l.max())*4;st=st[...,:T];v=v[:,:T]
            torch.manual_seed(92000+start);torch.cuda.manual_seed_all(92000+start)
            z=s.ae.encode((raw-s.mu)/s.sd)
            _,terms=derived_nll(s.m,z,txt,l,g,st,decoder=lambda x:s.ae.decode_for_valid_lengths(x,l),
                mean=s.mu,std=s.sd,scales=s.teacher.scales(),root_velocity=v)
            teacher.append(dict(start=start,reconstruction=float(terms['reconstruction']),
                                native_mse=float(terms['native_mse']),physical=float(terms['physical'])))
            torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
            pri=torch.rand(len(batch),int(l.max()),device=s.d)
            lat=s.m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=pri,root_velocity=v)
            dec=s.ae.decode_for_valid_lengths(lat,l)
            world=recover_from_ric(dec*s.sd+s.mu,22)
            enforced=enforce_root_velocity(world,v)
            scores=torch.nn.functional.cosine_similarity(semantic.encode_motion(dec,lens),
                semantic.encode_text([r['caption'] for r in batch])).tolist()
            for j,L in enumerate(lens.tolist()):
                native=world[j,:L];fixed=enforced[j,:L];target=ref[j,:L]
                err=float((root_velocity(fixed[None])[0,1:]-v[j,1:L]).abs().max())
                maxerr=max(maxerr,err)
                if err>1e-4:raise RuntimeError(('root enforcement error',err))
                torch.testing.assert_close(fixed-fixed[:,0:1],native-native[:,0:1],rtol=1e-4,atol=3e-6)
                for kind,w in [('native',native),('enforced',fixed)]:
                    row=extra_measure(w,target,g[j],st[j,:,:L],sc)
                    row.update(source=batch[j]['source'],root_mode=kind,text_cosine=scores[j],
                        text_score_basis='native decoded feature sequence')
                    rows.append(row)
            if start==0:
                import numpy as np
                np.savez_compressed(store/'examples.npz',reference=ref.cpu().numpy(),
                    correct=world.cpu().numpy(),enforced=enforced.cpu().numpy(),
                    lengths=lens.cpu().numpy(),sources=np.array([r['source'] for r in batch]))
    with gzip.open(path,'wt') as f:
        json.dump(dict(rows=rows,teacher_forced_batches=teacher,max_root_velocity_error_m_s=maxerr,
            cfg=1.,mar=18,ddpm=50,device=str(s.d),
            root_note='Native and enforced views share one generated latent; enforcement integrates the supplied velocity at decode.'),f,allow_nan=False)
    s.m.train(was);s.m.clip_model.eval()
