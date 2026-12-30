"""Narrow frozen-checkpoint causal trace for one C2 velocity block."""
import argparse, copy, csv, json, math, sys, gc
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent / "human-rewrite-gradient-conflict"))
import run_replay as replay
import run as training
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.foot_contact.geometry import support_indices
from utils.motion_process import recover_from_ric

SOURCE_ID, SOURCE_ITEM, REPLICA, FOOT, STATE = 9581, 43, 1, 1, 0
SEED_BASE, BATCH = 731904, 64

def write_csv(path, rows):
    rows=list(rows)
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def flatten(gs):
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1).double().cpu() for p,g in zip(PARAMS,gs)])

def grad(loss,retain=True):
    if not loss.requires_grad:return tuple(None for _ in PARAMS)
    return torch.autograd.grad(loss,PARAMS,retain_graph=retain,allow_unused=True)

def dot(gs,hs):
    total=torch.zeros((),device=PARAMS[0].device,dtype=torch.float64)
    for p,g,h in zip(PARAMS,gs,hs):
        if g is not None and h is not None: total=total+(g.detach().double()*h.detach().double()).sum()
    return float(total.cpu())

def dgroups(gs,gspeed):
    names=[n for n,p in MODEL.named_parameters() if p.requires_grad];out={}
    for name,p,g,h in zip(names,PARAMS,gs,gspeed):
        if name.startswith("MARTransformer."):key="MAR_transformer"
        elif name.startswith("DiffMLPs.") and any(z in name.lower() for z in ("physical","contact","condition")):key="contact_conditioning_projection"
        elif name.startswith("DiffMLPs."):key="diffusion_MLP_other"
        else:key="remaining_trainable"
        gg=torch.zeros_like(p) if g is None else g;hh=torch.zeros_like(p) if h is None else h
        row=out.setdefault(key,{"gradient_norm_sq_tensor":torch.zeros((),device=p.device,dtype=torch.float64),"dot_tensor":torch.zeros((),device=p.device,dtype=torch.float64)})
        row["gradient_norm_sq_tensor"]+=gg.detach().double().square().sum()
        row["dot_tensor"]+=(hh.detach().double()*gg.detach().double()).sum()
    for row in out.values():
        row["gradient_norm"]=math.sqrt(float(row.pop("gradient_norm_sq_tensor").cpu()));row["dot_gspeed_gcomponent"]=float(row.pop("dot_tensor").cpu());row["D_minus_dot"]=-row["dot_gspeed_gcomponent"]
    return out

def cpu_state(obj):
    if torch.is_tensor(obj):return obj.detach().cpu().clone()
    if isinstance(obj,dict):return {k:cpu_state(v) for k,v in obj.items()}
    if isinstance(obj,list):return [cpu_state(v) for v in obj]
    if isinstance(obj,tuple):return tuple(cpu_state(v) for v in obj)
    return copy.deepcopy(obj)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--device",default="cuda:1");ap.add_argument("--out",type=Path,required=True);ap.add_argument("--source-id",type=int,default=9581);ap.add_argument("--source-item",type=int,default=43);ap.add_argument("--replica",type=int,default=1);ap.add_argument("--foot",type=int,default=1);ap.add_argument("--state",type=int,default=0);ap.add_argument("--timestep",type=int,default=12);ap.add_argument("--expected-speed",type=float,default=None);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    global SOURCE_ID,SOURCE_ITEM,REPLICA,FOOT,STATE
    SOURCE_ID,SOURCE_ITEM,REPLICA,FOOT,STATE=a.source_id,a.source_item,a.replica,a.foot,a.state
    device=torch.device(a.device)
    if device.type!="cuda" or not torch.cuda.is_available():raise RuntimeError("CUDA required")
    torch.cuda.set_device(device);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    if replay.sha(replay.CKPT)!=replay.EXPECTED:raise RuntimeError("checkpoint SHA mismatch")
    ck=torch.load(str(replay.CKPT),map_location="cpu",weights_only=False,mmap=True)
    if (int(ck["total_it"]),int(ck["epoch"]),int(ck["offset"]))!=(2000,6,5440):raise RuntimeError("checkpoint position mismatch")
    mean_np=np.load(training.NORMALIZER/"Mean.npy").astype("float32");std_np=np.load(training.NORMALIZER/"Std.npy").astype("float32")
    mean=torch.as_tensor(mean_np,device=device);std=torch.as_tensor(std_np,device=device)
    ae=AE_models["AE_Model"](input_width=67);ae.load_state_dict(torch.load(training.AE,map_location="cpu",weights_only=False)["ae"],strict=True);ae.to(device).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(training.POST,map_location="cpu",weights_only=True)["state_dict"],strict=True);post.to(device).eval().requires_grad_(False)
    global MODEL,PARAMS
    MODEL=MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width,cond_mode="text",temporal_stride=ae.temporal_stride,contact_model=post).to(device)
    miss,unexp=MODEL.load_state_dict(ck["mardm"],strict=False)
    if unexp or any(not n.startswith("clip_model.") for n in miss):raise RuntimeError("model state mismatch")
    MODEL.train();MODEL.clip_model.eval();params=list(MODEL.parameters());PARAMS=[p for p in params if p.requires_grad]
    model_digest=replay.digest_params(MODEL);opt=torch.optim.AdamW(MODEL.parameters(),lr=2e-5,betas=(.9,.99),weight_decay=0.);opt.load_state_dict(copy.deepcopy(ck["opt_mardm"]));opt_state=cpu_state(opt.state_dict());original=[p.detach().clone() for p in params];del ck
    saved_states=[]
    for sg,lg in zip(opt_state["param_groups"],opt.param_groups):
        for pid,p in zip(sg["params"],lg["params"]):saved_states.append(opt_state["state"].get(pid,{}))
    def restore_frozen_state():
        with torch.no_grad():
            for p,o in zip(params,original):p.copy_(o)
        opt.zero_grad(set_to_none=True)
        for p,saved in zip(params,saved_states):
            opt.state.pop(p,None)
            if not saved:continue
            live=opt.state[p]
            for k,val in saved.items():live[k]=val.to(device=p.device if val.is_floating_point() else val.device) if torch.is_tensor(val) else copy.deepcopy(val)
        opt.zero_grad(set_to_none=True)
    def optimizer_matches():
        current=cpu_state(opt.state_dict())
        if current["param_groups"]!=opt_state["param_groups"]:return False
        if current["state"].keys()!=opt_state["state"].keys():return False
        for sid,sv in opt_state["state"].items():
            cv=current["state"][sid]
            if cv.keys()!=sv.keys():return False
            for k,vv in sv.items():
                if torch.is_tensor(vv):
                    if not torch.equal(cv[k],vv):return False
                elif cv[k]!=vv:return False
        return True
    dataset=training.dataset("train",mean_np,std_np);order=np.random.default_rng(3407+6-1).permutation(len(dataset));ids=order[5440+BATCH:5440+2*BATCH]
    if int(ids[SOURCE_ITEM])!=SOURCE_ID:raise RuntimeError(f"source item changed: {ids[SOURCE_ITEM]}")
    captions,motion,lengths,batch_hash=training.batch_at(dataset,ids,SEED_BASE+1,device)
    with torch.no_grad():
        latent=ae.encode(motion);text=MODEL.encode_text(captions);joints=recover_from_ric(motion*std+mean,22);b,frames=motion.shape[:2];side=torch.arange(2,device=device).repeat(b)
        torch.manual_seed(SEED_BASE+1001);torch.cuda.manual_seed_all(SEED_BASE+1001)
        geom,states=post.sample_posterior(joints[:,:,[7,8]].transpose(1,2).reshape(2*b,frames,3),joints[:,:,[10,11]].transpose(1,2).reshape(2*b,frames,3),lengths.repeat_interleave(2),side,text.repeat_interleave(2,0));geom=geom.reshape(b,12);states=states.reshape(b,2,frames)
    r=MODEL.diffmlps_batch_mul;t=a.timestep;forward_seed=SEED_BASE+5001;times=torch.full((r,b),t,device=device,dtype=torch.long)
    diff_capture={}
    hook=MODEL.DiffMLPs.register_forward_hook(lambda mod,ins,out: diff_capture.update({"output":out[1]}))
    torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
    recon,pred=MODEL.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
    hook.remove()
    diffpred=diff_capture["output"]
    decoded=ae.decode(pred.reshape(r*b,pred.shape[2],pred.shape[3]).transpose(1,2)).float();rep_lengths=lengths.repeat(r);rep_states=states.repeat(r,1,1);rep_geom=geom.repeat(r,1)
    obs=post.observation_likelihood;stick_sd=float(obs.scales()["stick_speed_sd"].detach().cpu());diffusion=MODEL.DiffMLPs.train_diffusion;postvars=torch.exp(torch.as_tensor(diffusion.posterior_log_variance_clipped,device=device,dtype=torch.float32));var=postvars[times.reshape(-1)]
    parts=training.physical_nll(decoded,rep_lengths,mean,std,rep_geom,rep_states,obs,var,replay.CPIDM,include_air_height=True);B=recon+sum(parts.values())
    pts,_,_=replay.support_velocities(decoded,rep_lengths,mean,std,rep_geom);x=replay.selected_velocity(pts,rep_states);ref_world=replay.build_world_motion(motion,lengths,mean,std);ref_pts=replay.support_points_from_world(ref_world,lengths,geom);y0=replay.selected_velocity(ref_pts,states);y=y0.unsqueeze(0).expand(r,-1,-1,-1,-1).reshape(r*b,2,frames-1,2)
    x4=x.reshape(r,b,2,frames-1,2);st4=rep_states.reshape(r,b,2,frames);blocks=replay.candidate_blocks(x4.reshape(r*b,2,frames-1,2),y,st4.reshape(r*b,2,frames),rep_lengths)
    flatbi=REPLICA*b+SOURCE_ITEM;targets=[q for q in blocks if q[0]==flatbi and q[1]==FOOT and q[2]==STATE and len(q[3])==1]
    if a.expected_speed is not None and targets:targets=[min(targets,key=lambda q:abs(float(q[4].norm(dim=-1).mean().detach())-a.expected_speed))]
    if len(targets)!=1:raise RuntimeError(f"expected one target block, got {len(targets)}")
    target=targets[0];edge=int(target[3][0]);v=target[4][0];vr=target[5][0];speed=v.norm();ref_speed=vr.norm();tau=stick_sd*torch.sqrt(postvars[t]/replay.CPIDM);denom=float(r*b)
    level_vars={"horizontal_support_velocity":x,"world_support_positions":pts,"decoded_motion_representation":decoded,"predicted_clean_latents":pred,"DiffMLP_masked_output_before_assembly":diffpred}
    level_rows=[]
    target_loss=replay.amplitude_block(target[4],target[5],tau*.125)/denom
    for lname,u in level_vars.items():
        try:
            gs_u=torch.autograd.grad(speed,u,retain_graph=True,allow_unused=True)[0]
            gl_u=torch.autograd.grad(target_loss,u,retain_graph=True,allow_unused=True)[0]
        except RuntimeError:
            gs_u=gl_u=None
        if gs_u is None or gl_u is None:
            level_rows.append({"level":lname,"speed_gradient_norm":None,"target_loss_gradient_norm":None,"D_minus_dot":None,"cosine":None,"status":"no connected gradient"})
        else:
            ndot=float(-(gs_u.detach().double()*gl_u.detach().double()).sum().cpu())
            ns=float(gs_u.detach().double().norm().cpu());nl=float(gl_u.detach().double().norm().cpu())
            level_rows.append({"level":lname,"speed_gradient_norm":ns,"target_loss_gradient_norm":nl,"D_minus_dot":ndot,"cosine":ndot/(ns*nl) if ns*nl else None,"status":"ok"})
    write_csv(a.out/"representation_gradients.csv",level_rows)
    groups={"A_target":[],"B_same_foot_replica":[],"C_other_foot_same_replica":[],"D_same_source_other_replica":[],"E_other_sources":[]}
    cats={"other_underpredicted_AIR":[],"other_overpredicted_AIR":[],"underpredicted_SLIDE":[],"overpredicted_SLIDE":[],"near_stationary":[]}
    c2_terms=[];c2_base_terms=[]
    for n in range(1,9):
        items=[q for q in blocks if len(q[3])==n and q[2] in (0,2,4,6)]
        if not items:continue
        bx=torch.stack([q[4] for q in items]);by=torch.stack([q[5] for q in items]);btau=torch.full((len(items),),float(tau.detach())*.125,device=device,dtype=bx.dtype)
        fx=torch.stack((torch.linalg.vector_norm(bx.sum(1)/math.sqrt(n),dim=-1),torch.linalg.vector_norm(bx-bx.mean(1,keepdim=True),dim=(1,2))),dim=-1)
        fy=torch.stack((torch.linalg.vector_norm(by.sum(1)/math.sqrt(n),dim=-1),torch.linalg.vector_norm(by-by.mean(1,keepdim=True),dim=(1,2))),dim=-1)
        nll=(fx-fy).square().sum(-1)/(2*btau.square())+torch.log(2*math.pi*btau.square())*(.5 if n==1 else 1.)
        base_tau=torch.full((len(items),),float(tau.detach()),device=device,dtype=bx.dtype)
        nll_base=(fx-fy).square().sum(-1)/(2*base_tau.square())+torch.log(2*math.pi*base_tau.square())*(.5 if n==1 else 1.)
        c2_terms.append(nll.sum()/denom)
        c2_base_terms.append(nll_base.sum()/denom)
        ids=[]
        for q in items:
            qi,qf,qs=q[:3]
            ids.append("A_target" if q is target else ("B_same_foot_replica" if qi==flatbi and qf==FOOT else ("C_other_foot_same_replica" if qi==flatbi else ("D_same_source_other_replica" if qi%b==SOURCE_ITEM else "E_other_sources"))))
        ps=bx.norm(dim=-1).mean(-1);rs=by.norm(dim=-1).mean(-1);ps_cpu=ps.detach().cpu().tolist();rs_cpu=rs.detach().cpu().tolist()
        masks={name:torch.tensor([z==name for z in ids],device=device) for name in groups}
        for name,mask in masks.items():
            if mask.any():groups[name].append(nll[mask].sum()/denom)
        cat_ids=[]
        for q,pv,rv in zip(items,ps_cpu,rs_cpu):
            if q is target:cat_ids.append(None);continue
            state=q[2]
            if rv < .05: cat = "near_stationary"
            elif state == 0 and pv < rv: cat = "other_underpredicted_AIR"
            elif state == 0 and pv > rv: cat = "other_overpredicted_AIR"
            elif state in (2,4,6) and pv < rv: cat = "underpredicted_SLIDE"
            elif state in (2,4,6) and pv > rv: cat = "overpredicted_SLIDE"
            else: cat = None
            cat_ids.append(cat)
        for name in cats:
            mask=torch.tensor([z==name for z in cat_ids],device=device)
            if mask.any():cats[name].append(nll[mask].sum()/denom)
    def summed(ls):return sum(ls,B.new_zeros(()))
    c2=summed(c2_terms);c2base=summed(c2_base_terms);rows=[];gs_speed=grad(speed)
    for name,loss in [(k,summed(vv)) for k,vv in groups.items()]+[(k,summed(vv)) for k,vv in cats.items()]:
        gi=grad(loss);dval=dot(gs_speed,gi);rows.append({"component":name,"loss":float(loss.detach()),"D_minus_dot_gspeed_gcomponent":-dval,"dot_gspeed_gcomponent":dval,"parameter_groups":json.dumps(dgroups(gi,gs_speed),sort_keys=True)})
    components={"reconstruction":recon,**{f"physical_{k}":v for k,v in parts.items()},"B":B,"C2_added_all":c2}
    for name,loss in components.items():
        gi=grad(loss);dval=dot(gs_speed,gi);rows.append({"component":name,"loss":float(loss.detach()),"D_minus_dot_gspeed_gcomponent":-dval,"dot_gspeed_gcomponent":dval,"parameter_groups":json.dumps(dgroups(gi,gs_speed),sort_keys=True)})
    # One-edge direct Gaussian derivative, with native replica/batch denominator and 64x precision.
    vl=v.detach().clone().requires_grad_(True);sr=vr.detach().norm();te=float((tau.detach()*.125).cpu());direct=(vl.norm()-sr).square()/(2*te*te*denom);gauto=torch.autograd.grad(direct,vl)[0]
    s0=float(v.detach().norm());sref=float(vr.detach().norm());ganal=(s0-sref)/(te*te*denom)*v.detach()/v.detach().norm();eps=1e-5;gfd=[]
    vd=v.detach().double();vrefd=vr.detach().double();ted=torch.tensor(te,device=device,dtype=torch.float64)
    for j in range(2):
        e=torch.zeros_like(vd);e[j]=1e-4
        fp=((vd+e).norm()-vrefd.norm()).square();fm=((vd-e).norm()-vrefd.norm()).square()
        gfd.append(float((fp-fm)/(4e-4*ted.square()*denom)))
    target_token0=edge//ae.temporal_stride;target_token1=(edge+1)//ae.temporal_stride;masked=(pred[REPLICA,SOURCE_ITEM]-latent[SOURCE_ITEM].transpose(0,1)).abs().amax(-1)>0
    state_names={0:"AIR",1:"FLAT_STICK",2:"FLAT_SLIDE",3:"FOREFOOT_STICK",4:"FOREFOOT_SLIDE",5:"TOE_TIP_STICK",6:"TOE_TIP_SLIDE"};support_id=int(support_indices(torch.tensor(STATE)))
    local={"source_id":SOURCE_ID,"batch_item":SOURCE_ITEM,"replica":REPLICA,"foot_index":FOOT,"foot":("left" if FOOT==0 else "right"),"state":STATE,"state_name":state_names[STATE],"timestep_index":t,"edge_index":edge,"frame_pair":[edge,edge+1],"destination_state":int(states[SOURCE_ITEM,FOOT,edge+1]),"support_index":support_id,"support_point":("PAD" if support_id==1 else "TOE_TIP"),"associated_token_indices":[target_token0,target_token1],"associated_token_masked_status":[bool(masked[target_token0]),bool(masked[target_token1])],"predicted_velocity_xz_m_s":v.detach().cpu().tolist(),"reference_velocity_xz_m_s":vr.detach().cpu().tolist(),"predicted_speed_m_s":s0,"reference_speed_m_s":sref,"tau_base_m_s":float(tau.detach().cpu()),"tau_eff_64x_m_s":te,"effective_variance_m2_s2":te*te,"native_denominator":denom,"edge_count":1,"batch_sha256":batch_hash,"checkpoint_sha256":replay.EXPECTED,"model_digest":model_digest,"world_denormalization":"decoded latent -> AE output * Std + Mean exactly once -> recover_from_ric"}
    (a.out/"target_reproduction.json").write_text(json.dumps(local,indent=2)+"\n")
    write_csv(a.out/"local_derivative.csv",[{"method":n,"gx":float(g[0]),"gz":float(g[1]),"gradient_norm":float(g.norm()),"negative_gradient_speed_derivative":float(-(v.detach()/v.detach().norm()*g).sum())} for n,g in (("analytic",ganal),("autograd",gauto),("central_finite_difference",torch.tensor(gfd,device=device)))])
    write_csv(a.out/"loss_contributions.csv",rows)
    # Exact gradient constructions and disposable optimizer directions.
    gB=grad(B);gC2base=grad(B+c2base)
    gextra=tuple(None if (ga is None and gb is None) else (torch.zeros_like(p) if ga is None else ga)-(torch.zeros_like(p) if gb is None else gb) for p,ga,gb in zip(PARAMS,gC2base,gB));candidates={"B":gB}
    for k in (1,4,16,64):candidates[f"C2_{k}x"]=tuple((torch.zeros_like(p) if gb is None else gb)+k*(torch.zeros_like(p) if ge is None else ge) for p,gb,ge in zip(PARAMS,gB,gextra))
    gsflat=flatten(gs_speed);updates=[];deltas={};update_vectors={}
    # Drop the forward/loss graph after all required gradients are materialized.
    del recon,decoded,parts,B,c2,c2base,target_loss,speed,ref_speed,pts,x,x4,st4,blocks,groups,cats,c2_terms,c2_base_terms,rows,gi,gC2base
    del pred,diffpred,level_vars,level_rows,targets,target,v,vr,items,bx,by,fx,fy,nll,ids,ps,rs,ps_cpu,rs_cpu,cat_ids,mask,loss,q
    gc.collect();torch.cuda.empty_cache()
    for name,g in candidates.items():
        gv=[torch.zeros_like(p) if z is None else z for p,z in zip(PARAMS,g)];norm=float(torch.linalg.vector_norm(torch.cat([z.detach().reshape(-1).double() for z in gv])).cpu())
        methods=["adamw_historical","raw_gradient","global_clip","adamw_zero_history"]
        if name in ("B","C2_64x"):methods += ["adamw_zero_first_moment","adamw_zero_second_moment"]
        for method in methods:
            with torch.no_grad():
                for p,o in zip(params,original):p.copy_(o)
            if not (name=="B" and method=="adamw_historical"):restore_frozen_state()
            else:opt.zero_grad(set_to_none=True)
            for p,z in zip(PARAMS,g):p.grad=None if z is None else z.clone()
            clipret=float(torch.nn.utils.clip_grad_norm_(MODEL.parameters(),1.).detach());clip=min(1.,1/clipret) if clipret>0 else 1.
            if method in ("raw_gradient","global_clip"):
                fac=1. if method=="raw_gradient" else clip;delta=tuple(-2e-5*fac*z.detach().clone() for z in gv)
            else:
                if method=="adamw_zero_history":opt.state.clear()
                if method=="adamw_zero_first_moment":
                    for st in opt.state.values():
                        if "exp_avg" in st:st["exp_avg"].zero_()
                if method=="adamw_zero_second_moment":
                    for st in opt.state.values():
                        if "exp_avg_sq" in st:st["exp_avg_sq"].zero_()
                opt.step();delta=tuple((p.detach()-o).clone() for p,o in zip(params,original))
            if method in ("raw_gradient","global_clip"):
                train_delta=delta
            else:
                train_delta=tuple(p.detach()-o for p,o in zip(PARAMS,[o for p,o in zip(params,original) if p.requires_grad]))
            df=torch.cat([z.detach().reshape(-1).double().cpu() for z in train_delta])
            if method=="adamw_historical":update_vectors[name]=df.clone()
            if method=="adamw_historical" and name in ("B","C2_64x"):deltas[(name,method)]=tuple(z.detach().clone() for z in train_delta)
            updates.append({"candidate":name,"method":method,"gradient_norm_preclip":norm,"clip_grad_norm_return":clipret,"clip_scale":clip if method!="raw_gradient" else 1.,"parameter_displacement_norm":float(df.norm()),"first_order_target_speed_change_m_s":float(torch.dot(gsflat,df)),"incremental_vs_B_same_method_m_s":None})
    for row in updates:
        if row["candidate"]!="B":
            row["incremental_vs_B_same_method_m_s"]=row["first_order_target_speed_change_m_s"]-next(z["first_order_target_speed_change_m_s"] for z in updates if z["candidate"]=="B" and z["method"]==row["method"])
    base_norm=next(z["parameter_displacement_norm"] for z in updates if z["candidate"]=="B" and z["method"]=="adamw_historical")
    for row in updates:
        dn=row["parameter_displacement_norm"]
        row["first_order_speed_change_normalized_to_B_displacement_m_s"]=row["first_order_target_speed_change_m_s"]*base_norm/dn if dn else None
        if row["method"]=="adamw_historical" and row["candidate"] in update_vectors:
            bv=update_vectors["B"];cv=update_vectors[row["candidate"]]
            row["relative_update_vector_difference_vs_B"]=float((cv-bv).norm()/bv.norm()) if row["candidate"]!="B" else 0.
            row["cosine_update_vs_B"]=float(torch.dot(cv,bv)/(cv.norm()*bv.norm())) if row["candidate"]!="B" else 1.
    inter=[]
    for cand in ("B","C2_64x"):
        delta=deltas[(cand,"adamw_historical")]
        for alpha in (0.,.001,.01,.02,.05,.1,.5,1.):
            with torch.no_grad():
                di=iter(delta)
                for p,o in zip(params,original):p.copy_(o+alpha*next(di) if p.requires_grad else o)
            torch.manual_seed(forward_seed);torch.cuda.manual_seed_all(forward_seed)
            with torch.no_grad():_,po=MODEL.forward_loss(latent,captions,lengths//ae.temporal_stride,geom,states,times,cond_vector=text)
            dec=ae.decode(po.reshape(r*b,po.shape[2],po.shape[3]).transpose(1,2)).float();pt,_,_=replay.support_velocities(dec,rep_lengths,mean,std,rep_geom);xo=replay.selected_velocity(pt,rep_states);sv=float(xo[flatbi,FOOT,edge].norm().cpu())
            inter.append({"candidate":cand,"alpha":alpha,"target_speed_m_s":sv,"speed_change_from_checkpoint_m_s":sv-s0})
            with torch.no_grad():
                for p,o in zip(params,original):p.copy_(o)
    amap={z["alpha"]:{} for z in inter}
    for z in inter:amap[z["alpha"]][z["candidate"]]=z["target_speed_m_s"]
    for z in inter:z["C2_64x_minus_B_m_s"]=amap[z["alpha"]]["C2_64x"]-amap[z["alpha"]]["B"]
    write_csv(a.out/"optimizer_interpolation.csv",updates+inter)
    restore_frozen_state()
    if replay.digest_params(MODEL)!=model_digest or any(not torch.equal(p,o) for p,o in zip(params,original)):raise RuntimeError("model restoration failure")
    if not optimizer_matches():raise RuntimeError("optimizer restoration failure")
    (a.out/"complete.json").write_text(json.dumps({"model_digest_unchanged":True,"optimizer_restored":True,"checkpoint_sha256":replay.EXPECTED,"device":torch.cuda.get_device_name(device),"source_id":SOURCE_ID,"batch_sha256":batch_hash},indent=2)+"\n")
    print(json.dumps({"source":SOURCE_ID,"speed":s0,"reference":sref,"model_digest_unchanged":True,"device":torch.cuda.get_device_name(device)}),flush=True)

if __name__=="__main__":main()
