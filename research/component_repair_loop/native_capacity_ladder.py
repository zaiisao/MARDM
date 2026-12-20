"""Bounded native-DDPM overfit ladder on coherent recorded training targets.

No generator output edits are applied. This is a capacity test, not a
held-out generalization experiment.
"""
from common import *
from generator import setup, pad_lat
from cv_stats import sample_chain
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
import argparse


@torch.no_grad()
def prepare(d,model,post,ae,count=2):
    rows=read(HERE/'manifests/splits.json')['splits']['train']
    chosen=[]
    for start in range(0,min(len(rows),256),4):
        rr=[dict(r,frames=64) for r in rows[start:start+4] if r['frames']>=64]
        if not rr:continue
        x,l,m,sd=baseline.tensors(rr,d)
        _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
        g,_=post.geometry_encoder(a,t,fl,side)
        frame,vel=post.compatibility(a,t,g,fl)
        txt=model.encode_text(['A person moves on a level floor.']*len(rr)).repeat_interleave(2,0)
        ini,edge=post.contact_prior(txt,g,side,196)
        st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,
            torch.Generator().manual_seed(2026124900+start))[0].reshape(len(rr),2,196).to(d)
        gc=g.reshape(-1,2,6);lo,_,_,speed,*_=observe_y(x,l,st,gc,m,sd)
        for i,r in enumerate(rr):
            ref=(st[i,:,:64]!=0).cpu().numpy()
            pred=(lo[i,:,:64].abs()<=.04).cpu().numpy()
            agreement=float((ref==pred).mean())
            switches=int(np.count_nonzero(np.diff(ref.astype(int),axis=-1)))
            if agreement>=.90 and switches>=2 and float(speed[i])<=.12:
                chosen.append(dict(id=r['source_id'],x=x[i:i+1],l=l[i:i+1],g=gc[i:i+1],
                    st=st[i:i+1],agreement=agreement,speed=float(speed[i]),switches=switches))
                if len(chosen)==count:return chosen,m,sd
    return chosen,m,sd


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=300);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(2026124901);d,model,post,ae=setup()
    examples,m,sd=prepare(d,model,post,ae)
    if len(examples)<1:raise RuntimeError('No training example met predeclared feasibility screen')
    model.eval().requires_grad_(False)
    model.conditioning_demanding_probability=1.
    model.diffusion_objective='native'
    names=[]
    for n,v in model.named_parameters():
        if n.startswith('DiffMLPs.') or n.startswith('contact_adapter.') or '.contact_cross_attn.' in n:
            v.requires_grad_(True);names.append(n)
    train=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(train,lr=1e-4,weight_decay=0.)
    caption='A person moves on a level floor.'
    with torch.no_grad():
        txt=model.encode_text([caption]).detach()
        for ex in examples:ex['z']=ae.encode(ex['x'][:,:64]).detach()
    model.encode_text=lambda caps:txt.expand(len(caps),-1)
    def evaluate(ex):
        out=[]
        with torch.no_grad():
            for seed in (301,302,303):
                torch.manual_seed(seed)
                lat=model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(-1,12),
                    contact_states=ex['st'][:,:,:64])
                y=torch.nn.functional.pad(ae.decode_for_valid_lengths(lat,ex['l']//4),(0,0,0,132))
                lo,j,_,sp,tr,sw,pen=observe_y(y,ex['l'],ex['st'],ex['g'],m,sd)
                ref=(ex['st'][0,:,:64]!=0).cpu().numpy()
                e,f=event_error(ref,(lo[0,:,:64].abs()<=.04).cpu().numpy())
                out.append(dict(mse=float((y[:,:64]-ex['x'][:,:64]).square().mean()),
                    event_error_s=e,event_f1=f,stick_cm_s=float(sp[0]*100),
                    root_travel_m=float(tr[0]),swing_m_s=float(sw[0]),penetration_m=float(pen[0])))
        return out
    results=[]
    for stage in range(1,len(examples)+1):
        before=[evaluate(examples[i]) for i in range(stage)]
        history=[]
        for step in range(a.steps):
            ids=[i%stage for i in range(4)]
            z=torch.cat([examples[i]['z'] for i in ids])
            g=torch.cat([examples[i]['g'] for i in ids]).reshape(-1,12)
            st=torch.cat([examples[i]['st'] for i in ids]);lens=torch.full((4,),16,device=d,dtype=torch.long)
            loss,_=model.forward_loss(z,[caption]*4,lens,geometry=g,contact_states=st[:,:,:64])
            opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(train,1.)
            if not torch.isfinite(gn):raise RuntimeError('Nonfinite gradient')
            opt.step()
            if (step+1)%50==0:history.append(dict(step=step+1,loss=float(loss.detach()),gradient=float(gn)))
        after=[evaluate(examples[i]) for i in range(stage)]
        results.append(dict(stage=stage,before=before,after=after,history=history))
        dump(HERE/'results/native_capacity_ladder.json',dict(examples=[
            {k:v for k,v in ex.items() if k in ('id','agreement','speed','switches')} for ex in examples],
            stages=results,trainable=names,steps_per_stage=a.steps,
            scope='Training-only native sampling, fixed text, geometry and plans. No output corrections.'))
        print('stage',stage,'before',before,'after',after,flush=True)
        if stage==1:
            b=np.mean([r['mse'] for r in before[0]]);c=np.mean([r['mse'] for r in after[0]])
            if c>.75*b:
                print('Stage 1 failed predeclared 25% native MSE improvement; stop ladder',flush=True)
                break
    path=STORE/'native_capacity_ladder.pt'
    torch.save({n:v.detach().cpu() for n,v in model.named_parameters() if n in names},path)
    print('checkpoint',path,sha(path),flush=True)

if __name__=='__main__':main()
