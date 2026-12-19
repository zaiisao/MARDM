"""Check the feasible planar subset of the external manual plan templates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from models.foot_contact.geometry import load_support_geometry,flat_ankle_to_toe_angle,support_point_positions
from models.foot_contact.semantics import classify_contact_transitions

def main():
 geom=load_support_geometry();g=torch.tensor([geom[k]['mean'] for k in ('left','right')],dtype=torch.float64)
 t=torch.arange(80,dtype=torch.float64)/20;ang=flat_ankle_to_toe_angle(g)
 direction=torch.stack((ang.cos(),ang.sin(),torch.zeros_like(ang)),-1)
 out=[]
 for name,state,speed in [('standing',1,0.),('sliding',2,.3)]:
  ankle=torch.zeros(2,80,3,dtype=torch.float64);ankle[:,:,0]=speed*t
  toe=ankle+.2*direction[:,None];points=support_point_positions(ankle,toe,g)
  ankle[:,:,1]-=points[:,:,1,1];toe[:,:,1]-=points[:,:,1,1]
  points=support_point_positions(ankle,toe,g)
  velocity=torch.diff(points[:,:,1],dim=1)[...,[0,2]].norm(dim=-1)*20
  st=torch.full((2,80),state);tc=classify_contact_transitions(st[:,:-1],st[:,1:])
  out.append(dict(case=name,pad_height_abs_max_m=float(points[:,:,1,1].abs().max()),
   heel_pad_height_difference_max_m=float((points[:,:,0,1]-points[:,:,1,1]).abs().max()),
   horizontal_speed_m_s=float(velocity.mean()),transition_class=int(tc[0,0])))
 dump(HERE/'results'/'plan_contracts.json',dict(cases=out,
  scope='Constructive planar support geometry only. Standing and sliding templates are feasible under these assumptions; other manual schedules remain heuristic.'))
if __name__=='__main__':main()
