"""Valid-length velocity features for the terminal native-event output."""
from common import *
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions
from utils.motion_process import recover_root_rot_pos,recover_from_ric,qrot

@torch.no_grad()
def features(ae,x,lens,st,g,m,sd):
 y=ae.decode_for_valid_lengths(x.transpose(1,2),lens//4)
 y=torch.nn.functional.pad(y,(0,0,0,196-y.shape[1]))*sd+m
 j=recover_from_ric(y,22);rot,_=recover_root_rot_pos(y)
 a,t,_=feet_from_world_joints(j)
 pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),g.reshape(-1,6)).reshape(-1,2,196,3,3)
 dest=support_indices(st[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
 vel=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)*20
 vel=qrot(rot[:,:-1,None].transpose(1,2).expand(-1,2,-1,-1),vel)
 stick=classify_contact_transitions(st[:,:,:-1],st[:,:,1:])==0
 valid=torch.arange(195,device=x.device)[None,None,:]+1<lens[:,None,None]
 v=vel[...,[0,2]]*(stick&valid)[...,None]
 v=torch.nn.functional.pad(v,(0,0,0,1)).reshape(-1,2,49,4,2)
 return v.permute(0,2,3,1,4).reshape(-1,49,16)
