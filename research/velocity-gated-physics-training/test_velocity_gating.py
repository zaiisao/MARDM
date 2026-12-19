import math
import pytest
import torch
from models.PhysMARD import PhysMARD
from models.foot_contact.geometry import load_support_geometry

def fixture():
 torch.manual_seed(19)
 b,f=3,8
 joints=torch.randn(b,f,22,3,dtype=torch.double)*.04
 joints[:,:,7,1]+=1; joints[:,:,8,1]+=1
 joints[:,:,10]=joints[:,:,7]+torch.tensor([.2,-.04,.01])
 joints[:,:,11]=joints[:,:,8]+torch.tensor([.2,.02,-.01])
 joints.requires_grad_()
 geom=torch.tensor(load_support_geometry()['left']['mean'],dtype=torch.double).reshape(1,1,6).expand(b,2,6).clone()
 states=torch.tensor([[[1,1,2,2,0,0,3,3]]*2,[[2]*8]*2,[[0]*8]*2])
 lengths=torch.tensor([7,5,3])
 scales=dict(air_height_mean=.12,air_height_sd=.1,contact_height_sd=.02,
             flat_pitch_sd=.1,other_pitch_mean=-.1,other_pitch_sd=.3,
             stick_speed_sd=.03,slide_speed_sd=.4,free_speed_sd=1.)
 return joints,geom,states,lengths,scales

def terms(j,g,s,l,c,**kw):
 return PhysMARD.contact_sticking_residual(j,g,s,l,contact_calibration=c,return_terms=True,**kw)

def total(t):return sum(t[k].sum() for k in ('height_nll','pitch_nll','velocity_nll'))

def test_default_and_explicit_full_parity():
 j,g,s,l,c=fixture()
 a=terms(j,g,s,l,c);b=terms(j,g,s,l,c,velocity_supervision='all')
 for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
 torch.testing.assert_close(torch.autograd.grad(total(a),j)[0],torch.autograd.grad(total(b),j)[0],rtol=0,atol=0)

@pytest.mark.parametrize('additive',[False,True])
def test_stick_only_and_padding(additive):
 j,g,s,l,c=fixture()
 kw={}
 if additive:
  kw['additive_variance']={k:torch.full((3,),.01,dtype=j.dtype) for k in
   ('air_height','contact_height','flat_pitch','other_pitch','stick_speed','slide_speed','free_speed')}
 a=terms(j,g,s,l,c,**kw);b=terms(j,g,s,l,c,velocity_supervision='stick',**kw)
 for k in ('height','pitch','height_nll','pitch_nll'):
  torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
 # First sample contains the only valid sticking transition.
 only=terms(j[:1,:2],g[:1],s[:1,:,:2],torch.tensor([2]),c,
            **({'additive_variance':{k:v[:1] for k,v in kw['additive_variance'].items()}} if additive else {}))
 torch.testing.assert_close(b['velocity_nll'][0],only['velocity_nll'][0])
 assert torch.equal(b['velocity_nll'][1:],torch.zeros_like(b['velocity_nll'][1:]))
 assert all(torch.isfinite(v).all() for v in b.values())
 vgrad=torch.autograd.grad(b['velocity_nll'].sum(),j,retain_graph=True)[0]
 assert torch.equal(vgrad[1:],torch.zeros_like(vgrad[1:]))
 assert torch.equal(vgrad[0,2:],torch.zeros_like(vgrad[0,2:]))
 grad=torch.autograd.grad(total(b),j)[0]
 for i,n in enumerate(l):assert torch.equal(grad[i,n:],torch.zeros_like(grad[i,n:]))

@pytest.mark.parametrize('additive',[False,True])
def test_full_matches_pinned_original_implementation(additive):
 import ast,subprocess,importlib
 module=importlib.import_module('models.PhysMARD')
 source=subprocess.check_output(['git','show','1ec24606a8c73ee26668e3579d4abd62dc4bea07:models/PhysMARD.py'],text=True)
 tree=ast.parse(source)
 cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PhysMARD')
 method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='contact_sticking_residual')
 method.decorator_list=[]
 namespace=dict(vars(module))
 exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),'pinned_original','exec'),namespace)
 j,g,s,l,c=fixture()
 kw={}
 if additive:
  kw['additive_variance']={k:torch.full((3,),.01,dtype=j.dtype) for k in
   ('air_height','contact_height','flat_pitch','other_pitch','stick_speed','slide_speed','free_speed')}
 ref=namespace['contact_sticking_residual'](j,g,s,l,contact_calibration=c,return_terms=True,**kw)
 cur=terms(j,g,s,l,c,velocity_supervision='all',**kw)
 for k in ref:torch.testing.assert_close(ref[k],cur[k],rtol=0,atol=0)
 torch.testing.assert_close(torch.autograd.grad(total(ref),j)[0],
                            torch.autograd.grad(total(cur),j)[0],rtol=0,atol=0)
