"""Measure support-selection jumps at state boundaries on the adapted model."""
import argparse,json
from pathlib import Path
import torch
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices
from models.root_velocity_oracle import enforce_root_velocity
from research.upstream_aligned_continuation.run import Setup,CACHE,write
from research.complete_root_velocity_oracle.run import load_start
from research.complete_root_velocity_oracle.common import panel_batches
from utils.motion_process import recover_from_ric

def jumps(world,g,st):
    pts=support_point_positions(world[:,[7,8]].transpose(0,1),
        world[:,[10,11]].transpose(0,1),g.reshape(2,6))
    ix=support_indices(st)
    change=st[:,1:]!=st[:,:-1]
    b=torch.arange(2,device=world.device)[:,None]
    t=torch.arange(1,len(world),device=world.device)[None,:]
    jump=(pts[b,t,ix[:,1:]]-pts[b,t,ix[:,:-1]]).norm(dim=-1)[change]*100
    return dict(state_boundaries=int(change.sum()),
        selection_jump_mean_cm=float(jump.mean()) if jump.numel() else None,
        selection_jump_max_cm=float(jump.max()) if jump.numel() else None)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    d=torch.device(a.device);s=Setup(d,0.);s.m.eval();load_start(s)
    vp=s.m.DiffMLPs.net.enable_root_velocity().weight
    vp.copy_(torch.load(a.run/'velocity_01000.pt',map_location=d,weights_only=False)['velocity_weight'])
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False);rows=[]
    for start,batch,_,raw,ref,lens,st,v,txt,g in panel_batches(s,val):
        l=lens//4;T=int(l.max())*4;v=v[:,:T];st=st[...,:T]
        torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
        pri=torch.rand(len(batch),int(l.max()),device=d)
        z=s.m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=pri,root_velocity=v)
        w=recover_from_ric(s.ae.decode_for_valid_lengths(z,l)*s.sd+s.mu,22)
        fixed=enforce_root_velocity(w,v)
        for j,L in enumerate(lens.tolist()):
            x=jumps(w[j,:L],g[j],st[j,:,:L])
            y=jumps(fixed[j,:L],g[j],st[j,:,:L])
            rows.append(dict(source=batch[j]['source'],native=x,enforced=y))
    write(a.run/'boundary.json',dict(rows=rows,definition='At each state change, distance between the old and new selected support points at the same frame; captures selection discontinuity, not pose discontinuity.'))
if __name__=='__main__':main()
