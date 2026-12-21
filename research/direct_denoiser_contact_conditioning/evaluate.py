"""Matched teacher-forced and native-generation evaluation on fixed sources."""
from research.direct_denoiser_contact_conditioning.train import *
from research.full_dataset_contact_diffusion_recovery.evaluate import metrics,events
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import classify_contact_transitions, support_indices, STICK, SLIDE
from utils.evaluators import MotionCLIP
from models.contact_conditioning import ordered_contact_features
from unittest.mock import patch
import argparse

def plans(st,lens):
    shift=st.clone();swap=st.flip(1);slide=st.clone()
    for j,L in enumerate(lens.tolist()):
        shift[j,:,:L]=st[j,:,:L].roll(12,-1)
    slide=torch.where(st==0,st,torch.where(st%2==1,st+1,st-1))
    return dict(correct=st,shifted=shift,side_swapped=swap,slide_swapped=slide)
def grounded(world,g):
    pts=support_point_positions(world[:,[7,8]].transpose(0,1),world[:,[10,11]].transpose(0,1),g.reshape(2,6))
    return pts[...,1].min(-1).values.abs()<=.04
def direction(w0,w1,g,s0,s1):
    a=(s1>0).float()-(s0>0).float()
    if not a.any():return None
    b=grounded(w1,g).float()-grounded(w0,g).float()
    return float((a*b).sum()/a.square().sum())
def slide_direction(w0,w1,g,s0,s1):
    a=classify_contact_transitions(s0[:,:-1],s0[:,1:])
    b=classify_contact_transitions(s1[:,:-1],s1[:,1:])
    change=((b==SLIDE).float()-(a==SLIDE).float())
    if not change.any():return None
    def speed(w):
        pts=support_point_positions(w[:,[7,8]].transpose(0,1),w[:,[10,11]].transpose(0,1),g.reshape(2,6))
        ix=support_indices(s0[:,1:])[...,None,None].expand(-1,-1,1,3)
        v=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)
        return v[...,[0,2]].norm(dim=-1)*2000
    return float(((speed(w1)-speed(w0))*change).sum()/change.square().sum())
def model_at(step,d):
    m=load_model(d)
    if step:
        ck=torch.load(STORE/f'projection_{step:05d}.pt',map_location='cpu',weights_only=False)
        m.DiffMLPs.net.contact_embed.weight.data.copy_(ck['weight'])
    return m
def world(y,mu,sd):return recover_from_ric(y*sd+mu,22)
def decode(ae,z,l):
    return ae.decode_for_valid_lengths(z.transpose(1,2),l)
@torch.no_grad()
def run(step,stage):
    torch.set_num_threads(2);seed(2026122104);d='cuda:0'
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    adapter=Adapter(va,emb,teacher,ae,mu,sd,d)
    m=model_at(step,d).eval();sc={k:float(v) for k,v in teacher.scales().items()}
    rows=json.loads((HERE/'panel_manifest.json').read_text())['rows']
    semantic=None
    sempath=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')
    if stage=='native' and sempath.exists():
        semantic=MotionCLIP(67).to(d).eval().requires_grad_(False)
        semantic.load_state_dict(torch.load(sempath,map_location='cpu',weights_only=False)['contrast_model'])
    out=[];folder=STORE/'generation';folder.mkdir(exist_ok=True)
    for start in range(0,len(rows),4):
        rr=rows[start:start+4];items=[tuple(r['entry']) for r in rr]
        z,l,txt,g,st,raw,lens=adapter.batch(items,seed_value=90017)
        z=z.transpose(1,2);nt=z.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]
        pp=plans(st,lens)
        if stage=='teacher':
            for ratio in (.5,1.):
                torch.manual_seed(2026122105+start)
                rank=torch.rand(valid.shape,device=d).masked_fill(~valid,2).argsort(1).argsort(1)
                mask=(rank<torch.ceil(l*ratio)[:,None])&valid
                inp=torch.where(mask[...,None],m.mask_latent.expand_as(z),z)
                sf=ordered_contact_features(st,valid)
                h0=m.forward(inp,txt,~valid,contact=m.contact_tokens(g,st,~valid))
                for ti in (0,12,25,49):
                    torch.manual_seed(2026122106+start+ti)
                    noise=torch.randn_like(z);t=torch.full((z.shape[0],nt),ti,device=d,dtype=torch.long)
                    xt=m.DiffMLPs.train_diffusion.q_sample(z,t,noise=noise)
                    preds={};mods={};projs={}
                    for name,ss in pp.items():
                        h=m.forward(inp,txt,~valid,contact=m.contact_tokens(g,ss,~valid))
                        s=ordered_contact_features(ss,valid)
                        v=m.DiffMLPs.net(xt[mask],t[mask],c=h[mask],s=s[mask])
                        full=z.clone();full[mask]=v;preds[name]=full
                        net=m.DiffMLPs.net
                        y=net.time_embed(t[mask])+net.cond_embed(h[mask])+net.contact_embed(s[mask])
                        mods[name]=net.res_blocks[0].adaLN_modulation(y)
                        projs[name]=net.contact_embed(s[mask])
                    wc=world(decode(ae,preds['correct'],l),mu,sd)
                    for name in pp:
                        ww=world(decode(ae,preds[name],l),mu,sd)
                        token_source=torch.arange(len(l),device=d)[:,None].expand_as(mask)[mask]
                        for j,L in enumerate(lens.tolist()):
                            tm=mask[j];sel=token_source==j
                            if not sel.any():continue
                            # Decoded changes are measured on corresponding valid frames.
                            delta=ww[j,:L]-wc[j,:L]
                            out.append(dict(source=rr[j]['source'],mode=name,ratio=ratio,t=ti,
                              mse=float((preds[name][j,tm]-z[j,tm]).square().mean()),
                              latent_change=float((preds[name][j,tm]-preds['correct'][j,tm]).square().mean().sqrt()),
                              projection_change=float((projs[name][sel]-projs['correct'][sel]).square().mean().sqrt()),
                              adaln_change=float((mods[name][sel]-mods['correct'][sel]).square().mean().sqrt()),
                              foot_change_m=float(delta[:,[7,8,10,11]].square().mean().sqrt()),
                              other_change_m=float(delta[:,[i for i in range(22) if i not in (7,8,10,11)]].square().mean().sqrt())))
        else:
            worlds={}
            for name in ('recorded','ae','correct','shifted','side_swapped','slide_swapped','absent'):
                ss=pp.get(name,st)
                if name=='recorded':y=(raw-mu)/sd
                elif name=='ae':y=decode(ae,z,l)
                else:
                    torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
                    priorities=torch.rand(len(l),nt,device=d)
                    if name=='absent':
                        original=m.contact_tokens
                        with patch.object(m,'contact_tokens',lambda gg,s,p:(original(gg,s,p)[0],None,None)), \
                             patch.object(m,'direct_contact',lambda s,p:None):
                            lat=m.generate(txt,l,18,1.,geometry=g,contact_states=ss,initial_priorities=priorities)
                    else:lat=m.generate(txt,l,18,1.,geometry=g,contact_states=ss,initial_priorities=priorities)
                    y=decode(ae,lat.transpose(1,2),l)
                ww=world(y,mu,sd);worlds[name]=ww
                scores=None
                if semantic is not None:
                    caps=[r['caption'] for r in rr]
                    scores=torch.nn.functional.cosine_similarity(semantic.encode_motion(y,lens),semantic.encode_text(caps)).tolist()
                if name=='correct':
                    np.savez_compressed(folder/f'step_{step:05d}_{start:03d}.npz',world=ww.cpu().numpy(),
                         reference=worlds['recorded'].cpu().numpy(),states=st.cpu().numpy(),lengths=lens.cpu().numpy(),
                         shifted=pp['shifted'].cpu().numpy(),swapped=pp['side_swapped'].cpu().numpy())
                for j,L in enumerate(lens.tolist()):
                    target=ss[j,:,:L]
                    r=metrics(ww[j,:L],g[j],target,sc)
                    r.update(source=rr[j]['source'],mode=name,text_cosine=None if scores is None else scores[j])
                    out.append(r)
            for name in ('shifted','side_swapped','slide_swapped'):
                for j,L in enumerate(lens.tolist()):
                    if name=='slide_swapped':
                        val=slide_direction(worlds['correct'][j,:L],worlds[name][j,:L],g[j],st[j,:,:L],pp[name][j,:,:L])
                    else:
                        val=direction(worlds['correct'][j,:L],worlds[name][j,:L],g[j],st[j,:,:L],pp[name][j,:,:L])
                    out.append(dict(source=rr[j]['source'],mode='response_'+name,directional=val))
        print(stage,step,start,'/',len(rows),flush=True)
    dump(HERE/f'{stage}_{step:05d}.json',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,required=True);p.add_argument('--stage',choices=['teacher','native'],required=True)
    a=p.parse_args();run(a.step,a.stage)
