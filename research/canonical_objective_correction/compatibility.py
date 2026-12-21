"""Quantify target and frozen-checkpoint sensitivity to historical padded encoding."""
import json
from pathlib import Path
import torch
from models.canonical_objective import shared_prediction,generation_regularizers
from research.reconstruction_motion_preservation_diagnostic.common import Context

OUT=Path(__file__).resolve().parent
@torch.no_grad()
def main():
    ctx=Context('cuda:2');rows=[]
    for start in range(0,48,4):
        batches=[ctx.batch(i) for i in range(start,start+4)]
        lens=torch.cat([b[6] for b in batches]);T=int(lens.max())
        pad=lambda x,n:torch.nn.functional.pad(x,(0,0,0,n-x.shape[1]))
        raw=torch.cat([pad(b[5],T) for b in batches])
        states=torch.cat([torch.nn.functional.pad(b[4],(0,T-b[4].shape[-1])) for b in batches])
        txt=torch.cat([b[2] for b in batches]);geom=torch.cat([b[3] for b in batches])
        x=(raw-ctx.mu)/ctx.sd
        old=ctx.ae.encode(x);new=ctx.ae.encode_for_valid_lengths(x,lens)
        l=lens//4
        for variant in ('00000_raw','00100_raw','00250_raw'):
            ctx.load(variant)
            preds=[]
            for z in (old,new):
                torch.manual_seed(74100+start)
                p,_,_=shared_prediction(ctx.m,z,txt,l,geom,states,
                    sequence_t=torch.full((4,),25,device=ctx.d),
                    mask=torch.arange(T//4,device=ctx.d)[None]<l[:,None])
                preds.append(p)
            for j,L in enumerate(lens.tolist()):
                n=L//4
                rec=[]
                for p in preds:
                    dec=ctx.ae.decode(p[j:j+1,:,:n])
                    reg=generation_regularizers(dec,lengths=lens[j:j+1],mean=ctx.mu,std=ctx.sd,
                        geometry=geom[j:j+1],states=states[j:j+1,:,:L],scales=ctx.teacher.scales())
                    rec.append({k:float(v) for k,v in reg.items()})
                rows.append(dict(source=ctx.panel[start+j]['source'],variant=variant,
                    target_rms=float((old[j,:,:n]-new[j,:,:n]).square().mean().sqrt()),
                    prediction_rms=float((preds[0][j,:,:n]-preds[1][j,:,:n]).square().mean().sqrt()),
                    old_regularizers=rec[0],corrected_regularizers=rec[1]))
    (OUT/'results/compatibility.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
