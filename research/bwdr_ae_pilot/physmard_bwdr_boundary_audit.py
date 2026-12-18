"""BWDR boundary decomposition and oracle audit. NumPy only; no training.
Run with --stats path/to/bwdr_stats.npz.
Optional --arrays file.npz: raw (unnormalized) BWDR arrays "reference", "prediction"
of shape [N,T,67], and integer "lengths" [N], complete 4-frame blocks.
"""
import argparse, json, itertools
import numpy as np
FEET=np.array([7,8,10,11])
W=np.array([.25,.5,.75])
FPS=20.
def decode_world(y):
    """Independent direct-world inverse: no yaw needed for world joints."""
    n=len(y)//4
    d=np.zeros((len(y),3));d[:,[0,2]]=y[:,1:3]
    r=np.cumsum(np.vstack([np.zeros((1,3)),d[:-1]]),axis=0)
    s=y.reshape(n,4,67)
    # Invert mean+three first differences, in world coordinates relative to mean root.
    D=np.diff(np.eye(4),axis=0);P=np.linalg.pinv(D)
    joint=np.einsum('ab,nbjc->najc',P,s[:,:3,4:].reshape(n,3,21,3))
    joint+=s[:,3,4:].reshape(n,1,21,3)/2+r.reshape(n,4,3).mean(1)[:,None,None,:]
    r[:,1]=(s[:,3,3,None]/2+np.einsum('ab,nb->na',P,s[:,:3,3])).reshape(-1)
    return np.concatenate([r[:,None],joint.reshape(-1,21,3)],axis=1)
def components(e):
    """[N-1,21,3] velocity contributions, metres/sec, exact linear identity."""
    b=e.reshape(-1,4,67)
    a=b[:,3,4:].reshape(-1,21,3)
    s=b[:,:3,4:].reshape(-1,3,21,3)
    d=np.zeros((len(b),4,3));d[:,:,[0,2]]=b[:,:,1:3]
    A=(a[1:]-a[:-1])/2
    S=-np.einsum('t,ntjc->njc',W,s[:-1])-np.einsum('t,ntjc->njc',W[::-1],s[1:])
    R=d[:-1,3]+np.einsum('t,ntc->nc',W,d[:-1,:3])+np.einsum('t,ntc->nc',W[::-1],d[1:,:3])
    return np.stack([A,S,np.broadcast_to(R[:,None,:],A.shape)],axis=0)*FPS
def audit(ref,pred):
    clean=decode_world(ref);recon=decode_world(pred)
    v=np.diff(clean,axis=0)*FPS
    dv=(np.diff(recon,axis=0)-np.diff(clean,axis=0))*FPS
    c=components(pred-ref)
    np.testing.assert_allclose(c.sum(0),dv[3::4,1:],atol=1e-10,rtol=1e-9)
    boundary=v[3::4,FEET]
    mask=(np.minimum(clean[3:-1:4,FEET,1],clean[4::4,FEET,1])<.08)&(np.linalg.norm(boundary[:,:,[0,2]],axis=-1)<.05)
    return c[:, :, FEET-1],boundary,mask
def summarize(c,v,mask):
    full=c.sum(0)
    energy=np.einsum('ibjc,kbjc->ik',c,c)/np.prod(c.shape[1:-1])
    out={'energy_matrix_m2_s2':energy.tolist(),'energy_total':float(energy.sum()),'n_boundary_joint_edges':int(np.prod(c.shape[1:-1])),'n_sticking':int(mask.sum()),'oracles':{}}
    if mask.any():
        cc=c[..., [0,2]][:,mask,:]
        out['sticking_horizontal_error_energy_matrix_m2_s2']=(np.einsum('inc,knc->ik',cc,cc)/mask.sum()).tolist()
    # All 8 exact substitutions, retaining cross terms in full factorial.
    for bits in itertools.product([0,1],repeat=3):
        remain=np.array(bits)==0
        err=c[remain].sum(0)
        sp=np.linalg.norm((v+err)[...,[0,2]],axis=-1)
        out['oracles']['_'.join(n for n,b in zip(['anchor','displacement','root'],bits) if b) or 'none']={'boundary_vector_rmse':float(np.sqrt(np.mean(np.sum(err**2,axis=-1)))),'sticking_speed_cm_s':float(sp[mask].mean()*100) if mask.any() else None}
    return out
def sensitivity(std):
    out={}
    for name,joints,axes in [('feet_xyz',FEET,[0,1,2]),('feet_xz',FEET,[0,2]),('all_nonroot_xyz',range(1,22),[0,1,2])]:
        f=np.array([4+3*(j-1)+c for j in joints for c in axes])
        r=np.array([std[0,1] if c==0 else std[0,2] if c==2 else 0 for j in joints for c in axes])
        rb=np.array([std[1,1] if c==0 else std[1,2] if c==2 else 0 for j in joints for c in axes])
        var=np.array([.5*np.mean(std[1,f]**2),2*(W@W)*np.mean(std[0,f]**2),2*(W@W)*np.mean(r*r)+np.mean(rb*rb)])
        out[name]={'component_coordinate_rms_gain_m_s':(FPS*np.sqrt(var)).tolist(),'variance_shares_if_iid_equal_normalized_noise':(var/var.sum()).tolist(),'boundary_to_interior_rms_ratio':float(np.sqrt(var.sum()/np.mean(std[0,f]**2)))}
    return out
def synthetic(std):
    rng=np.random.default_rng(762)
    # stationary synthetic low feet, root translates, non-root world feet fixed.
    n=50000;y=np.zeros((n*4,67));y[:,1]=.02
    # constant world positions relative to mean root, hence block anchors change.
    root=np.arange(n*4)*.02
    a=np.zeros((n,21,3));a[:,:,0]=-2*root.reshape(n,4).mean(1)[:,None];a[:,:,1]=.04
    y[3::4,4:]=a.reshape(n,-1);y[3::4,3]=2.
    p=decode_world(y)
    np.testing.assert_allclose(np.diff(p[:,1:],axis=0),0,atol=1e-10)
    # test full exact decomposition and synthetic unit noise.
    z=rng.normal(0,.01,y.shape);phase=np.tile([0,0,0,1],n)
    err=z*std[phase]
    c,v,m=audit(y,y+err);out=summarize(c,v,m)
    out['measured_variance_shares']= (np.diag(out['energy_matrix_m2_s2'])/out['energy_total']).tolist()
    # show persistent equal anchor offset vs alternating anchor error
    x=np.zeros((16,67));x[3::4,4+3*(7-1)]=.04
    c0=components(x)
    x[7::8,4+3*(7-1)]*=-1
    c1=components(x)
    out['anchor_correlation_example']={'constant_4cm_anchor_abs_error_speed':float(abs(c0).max()),'alternating_4cm_anchor_abs_error_speed':float(abs(c1).max())}
    # hierarchical larger blocks: exact inverses and bounded local drift, missing edges.
    out['block_tradeoff']=[]
    for b in [2,4,8,16,196]:
        D=np.diff(np.eye(b),axis=0)
        inv=np.linalg.pinv(D)
        coeff=np.concatenate([np.ones((1,b))/np.sqrt(b),D],axis=0)
        rec=np.concatenate([np.ones((b,1))/np.sqrt(b),inv],axis=1)
        np.testing.assert_allclose(rec@coeff,np.eye(b),atol=1e-11)
        out['block_tradeoff'].append({'block':b,'explicit_edge_fraction':(b-1)/b,'fixed_root_inverse_gain':float(np.linalg.norm(inv,2))})
    out['alternative_anchor_weights']=[]
    for name,w in [('first',[1,0,0,0]),('mean',[.25]*4),('endpoint_midpoint',[.5,0,0,.5])]:
        w=np.array(w);D=np.diff(np.eye(4),axis=0)
        enc=np.vstack([w,D]);dec=np.linalg.inv(enc)
        np.testing.assert_allclose(dec@enc,np.eye(4),atol=1e-12)
        a=np.cumsum(w)[:-1];b=1-a
        out['alternative_anchor_weights'].append({'name':name,'displacement_variance_gain':float(a@a+b@b),'root_variance_gain':float(1+a@a+b@b),'anchor_mean_position_variance_gain':2.0})
    return out
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stats',required=True);ap.add_argument('--arrays')
    a=ap.parse_args();std=np.load(a.stats)['phase_std'].astype(float)
    out={'sensitivity':sensitivity(std),'synthetic':synthetic(std)}
    if a.arrays:
        arr=np.load(a.arrays,allow_pickle=False);cs=[];vs=[];ms=[];rows=[]
        for ref,pred,L in zip(arr['reference'],arr['prediction'],arr['lengths']):
            L=int(L)
            if L<8 or L%4:raise ValueError('require >=8 valid frames divisible by 4')
            c,v,m=audit(ref[:L].astype(float),pred[:L].astype(float));cs.append(c);vs.append(v);ms.append(m);rows.append(summarize(c,v,m))
        out['actual']=summarize(np.concatenate(cs,axis=1),np.concatenate(vs),np.concatenate(ms));out['actual_per_motion']=rows
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
