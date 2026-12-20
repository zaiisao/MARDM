"""Opt-in native event and terminal physical readouts for P0 at CFG 1."""
from contextlib import contextmanager
from pathlib import Path
import hashlib, json, sys
import torch

REPAIRS=Path(__file__).resolve().parent
sys.path.insert(0,str(REPAIRS.parent))
sys.path.insert(0,str(REPAIRS))
from native_event_v1 import load as load_event, apply as apply_event
from event_plan import install as install_event
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices, classify_contact_transitions
from utils.motion_process import recover_root_rot_pos, recover_from_ric, qrot

def load(device):
    spec=json.loads(Path(__file__).with_suffix('.json').read_text())
    path=Path(spec['physical_checkpoint'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['physical_sha256']:
        raise ValueError('Native physical checkpoint checksum mismatch')
    return dict(event=load_event(device),physical=torch.load(path,map_location=device,weights_only=True)['w'])

@torch.no_grad()
def physical_features(ae,x,lens,st,g,m,sd):
    y=ae.decode_for_valid_lengths(x.transpose(1,2),lens//4)
    y=torch.nn.functional.pad(y,(0,0,0,196-y.shape[1]))*sd+m
    j=recover_from_ric(y,22)
    rot,_=recover_root_rot_pos(y)
    a,t,_=feet_from_world_joints(j)
    pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),
        g.reshape(-1,6)).reshape(-1,2,196,3,3)
    dest=support_indices(st[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
    vel=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)*20
    vel=qrot(rot[:,:-1,None].transpose(1,2).expand(-1,2,-1,-1),vel)
    stick=classify_contact_transitions(st[:,:,:-1],st[:,:,1:])==0
    valid=torch.arange(195,device=x.device)[None,None,:]+1<lens[:,None,None]
    v=vel[...,[0,2]]*(stick&valid)[...,None]
    v=torch.nn.functional.pad(v,(0,0,0,1)).reshape(-1,2,49,4,2)
    return v.permute(0,2,3,1,4).reshape(-1,49,16)

@contextmanager
def install(model,states,weights,cfg=1):
    if cfg!=1:
        raise ValueError('Native event and physical readouts are scoped to CFG 1')
    with install_event(model,states,weights['event']['event_adapter']):
        yield

@torch.no_grad()
def finish(latents,states,lengths,geometry,ae,mean,std,weights):
    latents=apply_event(latents,states,lengths,weights['event'])
    nt=latents.shape[-1]
    if nt>49:
        raise ValueError('Expected at most 49 latent tokens')
    full=torch.nn.functional.pad(latents.transpose(1,2),(0,0,0,49-nt))
    f=physical_features(ae,full,lengths,states,geometry,mean,std)
    valid=torch.arange(nt,device=latents.device)[None]<lengths[:,None]//4
    return latents+( (f[:,:nt]@weights['physical'])*valid[...,None]).transpose(1,2)
