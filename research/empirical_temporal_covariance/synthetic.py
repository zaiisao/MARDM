"""Equal velocity-RMS trajectory comparisons, with actual frozen scales."""
import argparse,json,math
from pathlib import Path
import torch
from models.empirical_sticking import load_covariance
from models.correlated_sticking import sticking_nll

def main():
    p=argparse.ArgumentParser();p.add_argument('--covariance',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2)
    cov=load_covariance(a.covariance)
    t=torch.arange(21,dtype=torch.double)
    paths=dict(constant=t,parabolic_return=t*(20-t),
       brief_return=torch.where(t<=3,t,torch.where(t<=6,6-t,0.)),alternating=(-1.)**t)
    rows={}
    for name,x in paths.items():
        x=x-x[0];x=x*.05/(torch.diff(x).square().mean().sqrt()/.05)
        v=torch.stack((torch.diff(x)/.05,torch.zeros(20,dtype=torch.double)),-1)[None,None].requires_grad_()
        m=torch.ones(1,1,20,dtype=torch.bool)
        losses=dict(original=sticking_nll(v,m,.032643504440784454,0.),
            previous=sticking_nll(v,m,.032643504440784454,.014039623280147436),
            empirical=cov(v,m,.032643504440784454))
        zeros=torch.zeros_like(v)
        constants=dict(original=sticking_nll(zeros,m,.032643504440784454,0.),
          previous=sticking_nll(zeros,m,.032643504440784454,.014039623280147436),
          empirical=cov(zeros,m,.032643504440784454))
        vals={}
        for k,loss in losses.items():
            g,=torch.autograd.grad(loss,v,retain_graph=True)
            vals[k]=dict(nll_historical_offset=float(loss.detach()),full_gaussian_nll=float(loss.detach())+20*math.log(2*math.pi*.032643504440784454**2),velocity_gradient_norm=float(g.norm()),quadratic=float((loss.detach()-constants[k]).detach()))
        for k in vals:
            vals[k]['quadratic_fraction_of_original']=vals[k]['quadratic']/vals['original']['quadratic']
            vals[k]['gradient_fraction_of_original']=vals[k]['velocity_gradient_norm']/vals['original']['velocity_gradient_norm']
        rows[name]=dict(velocity_rms=float(v.detach().square().sum(-1).mean().sqrt()),
            peak_cm=float(x.abs().max()*100),endpoint_cm=float(x[-1].abs()*100),duration_s=1.,scores=vals)
    a.out.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
