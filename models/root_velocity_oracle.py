"""Frame-aligned world-horizontal velocity oracle utilities."""
import torch

DT = 0.05

def root_velocity(world):
    """[B,T,J,3] world joints -> [B,T,2] m/s, destination indexed."""
    v=torch.diff(world[:,:,0,:][...,[0,2]],dim=1)/DT
    return torch.cat((torch.zeros_like(v[:,:1]),v),dim=1) if world.shape[1]>1 else world.new_zeros(world.shape[0],1,2)

def ordered_velocity(velocity, valid_tokens):
    """Keep four ordered frame velocities per token, with padded tokens zero."""
    b,n=valid_tokens.shape
    if velocity.shape!=(b,4*n,2):
        raise ValueError('velocity must have shape [B,4*L,2]')
    v=velocity.reshape(b,n,8)
    return torch.where(valid_tokens[...,None],v,torch.zeros_like(v))

def enforce_root_velocity(world, velocity):
    """Integrate supplied horizontal velocity from the predicted initial root."""
    if velocity.shape!=(world.shape[0],world.shape[1],2):
        raise ValueError('velocity must have shape [B,T,2]')
    # Frame zero is the initial position. Its velocity is undefined.
    displacement=torch.cat((torch.zeros_like(velocity[:,:1]),
                            velocity[:,1:].cumsum(1)*DT),dim=1)
    target=world[:,0:1,0,:][...,[0,2]]+displacement
    shift=target-world[:,:,0,:][...,[0,2]]
    translation=torch.stack((shift[...,0],torch.zeros_like(shift[...,0]),shift[...,1]),dim=-1)
    return world+translation[:,:,None,:]
