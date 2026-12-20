"""Check the frozen physical readout with native zero-padded token boundaries."""
import physical_velocity_features as pv
import torch
original=pv.load
def load(split):
 z,x,mask,st,g,lens,m,sd=original(split)
 valid=torch.arange(x.shape[1])[None]<lens[:,None]//4
 x=x*valid[...,None]
 return z,x,mask,st,g,lens,m,sd
if __name__=='__main__':
 pv.load=load
 pv.evaluate('_constrained_zero_padding','_constrained')
