"""One fixed recorded fixture, full checkpoint, autograd only."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from physmard_direct_profile import load_profile
HERE=Path(__file__).parent
CACHE=Path('/disk3/jaehoon/full_dataset_contact_20261221')
DATA=Path('/disk4/jaehoon/HumanML3D')
ARCHIVE=Path('/disk1/jaehoon/direct_only_contact_training_20261222/generation/step_02000_000.npz')


def main():
    torch.set_num_threads(2);torch.manual_seed(20261221)
    d='cuda:0'
    m,ae,q,_=load_profile(device=d)
    m.encode_text=lambda x:x
    selected=['DiffMLPs.net.contact_embed.weight','DiffMLPs.net.final_layer.linear.weight',
              'MARTransformer.0.attn.key.weight']
    named=dict(m.named_parameters())
    for name in selected:named[name].requires_grad_(True)
    params=[named[n] for n in selected]
    row=json.loads((HERE/'panel_manifest.json').read_text())['rows'][0]
    ds=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    i,c,a,_=row['entry'];mid=ds['motions'][i]['mid']
    raw=torch.tensor(np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[a:a+32,:67],
                     dtype=torch.float32,device=d)[None]
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    text=emb[[c]].to(d,dtype=torch.float32)
    states=torch.tensor(np.load(ARCHIVE)['states'][:1,:,:32],device=d)
    geom=q.smpl_mean.reshape(1,12)
    scales=q.scales()
    with torch.no_grad():z=ae.encode((raw-mu)/sd)
    lens=torch.tensor([8],device=d)
    t=torch.tensor([25],device=d)
    noise=torch.randn_like(z)
    def proxy():
        return m.differentiable_physics_proxy(z,text,lens,decoder=lambda x:ae.decode_for_valid_lengths(x,lens),
            mean=mu,std=sd,geometry=geom,contact_states=states,contact_calibration=scales,
            sequence_t=t,noise=noise)
    # Compare MAR and denoiser on identical noisy inputs and fixed targets.
    with torch.no_grad():
        pad=torch.zeros(1,8,device=d,dtype=torch.bool)
        hidden=m.forward(z.transpose(1,2),text,pad,contact=m.contact_tokens(geom,states,pad))
        swapped=states.flip(1)
        hidden_swap=m.forward(z.transpose(1,2),text,pad,contact=m.contact_tokens(geom,swapped,pad))
        hidden_geom=m.forward(z.transpose(1,2),text,pad,contact=m.contact_tokens(geom+.01,states,pad))
        net=m.DiffMLPs.net
        xt=z.transpose(1,2).reshape(8,-1)
        tt=t.expand(8)
        pred=net(xt,tt,hidden.reshape(8,-1),m.direct_contact(states,pad).reshape(8,56))
        pred_swap=net(xt,tt,hidden.reshape(8,-1),m.direct_contact(swapped,pad).reshape(8,56))
        invariance=dict(mar_state_max=float((hidden-hidden_swap).abs().max()),
                        mar_geometry_rms=float((hidden-hidden_geom).square().mean().sqrt()),
                        denoiser_state_rms=float((pred-pred_swap).square().mean().sqrt()))
    assert invariance["mar_state_max"] == 0 and invariance["mar_geometry_rms"] > 0 and invariance["denoiser_state_rms"] > 0
    motion,loss,metrics,_=proxy()
    prediction_grads=torch.autograd.grad(motion.square().mean(),params,retain_graph=True,allow_unused=True)
    prediction_norms={n:None if g is None else float(g.float().norm()) for n,g in zip(selected,prediction_grads)}
    assert all(v is not None and v > 0 for v in prediction_norms.values())
    norms={}
    for name in ('contact_height_nll_graph','contact_pitch_nll_graph','contact_velocity_nll_graph'):
        grads=torch.autograd.grad(metrics[name],params,retain_graph=True,allow_unused=True)
        norms[name]={n:None if g is None else float(g.float().norm()) for n,g in zip(selected,grads)}
        assert all(g is not None and torch.isfinite(g).all() and g.abs().sum()>0 for g in grads),norms[name]
    # Fixed target, geometry, text, noise and timestep. Intervene on input features only.
    original=m.direct_contact
    with torch.no_grad(), patch.object(m,'direct_contact',lambda s,p:original(s.flip(1),p)):
        changed,_,_,_=proxy()
    delta=float((motion.detach()-changed).square().mean().sqrt())
    assert delta>0
    # Optional penetration factor is evaluated on the same prediction, with canonical scaling.
    from utils.motion_process import recover_from_ric
    joints=recover_from_ric(motion.detach()*sd+mu,22)
    penetration=float(m.ground_penetration_nll(joints,lens*4,t))
    output=dict(source=row['source'],device=d,gpu=torch.cuda.get_device_name(0),timestep=25,
        fixed_target_input_side_swap_motion_rms=delta,gradient_norms=norms,
        physical_nll=float(loss.detach()),components={k:float(metrics[k].detach()) for k in
            ('contact_height_nll_graph','contact_pitch_nll_graph','contact_velocity_nll_graph')},
        optional_penetration_nll=penetration,
        ae_and_armc_frozen=all(not p.requires_grad for mod in (ae,q) for p in mod.parameters()),
        invariance=invariance,prediction_gradient_norms=prediction_norms,
        optimizer_steps=0,diagnostic_parameter_selection='temporary autograd ownership only')
    (HERE/'checkpoint_gradients.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':main()
