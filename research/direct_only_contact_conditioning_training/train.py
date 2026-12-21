"""Train only a zero-initialized ordered-contact projection."""
from research.direct_denoiser_contact_conditioning.prepare import *
from models.contact_conditioning import ordered_contact_features
from models.MARDM import MARDM
import time
SOURCE_STORE=STORE
SOURCE_HERE=HERE
HERE=Path(__file__).resolve().parent
STORE=Path('/disk1/jaehoon/direct_only_contact_training_20261222')

CONFIG=dict(seed=2026122102,updates=2000,native_batch=16,pair_batch=4,lr=0.001,
            weight_decay=0.,clip=1.,milestones=[100,500,1000,2000],
            baseline=str(__import__('research.full_dataset_contact_diffusion_recovery.common',fromlist=['STORE']).STORE/'step_10000.pt'),
            device='cuda:0',objective='native xstart feature MSE + calibrated paired difference MSE',
            trainable='diffusion net contact_embed.weight only')
def load_model(d,enable=True):
    m=generator(d).eval().requires_grad_(False)
    path=Path(CONFIG['baseline'])
    ck=torch.load(path,map_location='cpu',weights_only=False)
    inc=m.load_state_dict(ck['model'],strict=False)
    assert not inc.unexpected_keys and all(k.startswith('clip_model.') for k in inc.missing_keys),str(inc)
    if enable:
        m.DiffMLPs.net.enable_direct_contact()
        m.enable_direct_only_contact()
    m.encode_text=lambda x:x
    return m
def pair_loss(m,z,ix,d):
    l=torch.as_tensor(z['lengths'][ix],device=d);nt=int((l//4).max());b=len(ix)
    ctx=torch.as_tensor(z['context'][ix],device=d)[:,:nt]
    mask=torch.as_tensor(z['mask'][ix],device=d)[:,:nt]
    target=torch.as_tensor(z['targets'][ix],device=d)[:,:,:nt]
    g=torch.as_tensor(z['geometry'][ix],device=d)
    st=torch.as_tensor(z['states'][ix],device=d)[:,:,:,:4*nt]
    txt=torch.as_tensor(z['texts'][ix],device=d,dtype=torch.float32)
    valid=torch.arange(nt,device=d)[None]<l[:,None]//4
    inp=torch.where(mask[...,None],m.mask_latent.expand_as(ctx),ctx).repeat_interleave(2,0)
    valid=valid.repeat_interleave(2,0); mask=mask.repeat_interleave(2,0)
    states=st.reshape(b*2,2,4*nt)
    ct=m.contact_tokens(g.repeat_interleave(2,0),states,~valid)
    hidden=m.forward(inp,txt.repeat_interleave(2,0),~valid,contact=ct)[mask]
    s=ordered_contact_features(states,valid)[mask]
    y=target.reshape(b*2,nt,-1)[mask]
    lengths=mask.sum(1).tolist()
    count=sum(lengths[::2]);diff=m.DiffMLPs.train_diffusion
    t=torch.randint(diff.num_timesteps,(count,),device=d);noise=torch.randn(count,y.shape[-1],device=d)
    ts=[];ns=[];p=0
    for n in lengths[::2]:
        ts.extend([t[p:p+n],t[p:p+n]]);ns.extend([noise[p:p+n],noise[p:p+n]]);p+=n
    ts=torch.cat(ts);ns=torch.cat(ns)
    pred=m.DiffMLPs.net(diff.q_sample(y,ts,noise=ns),ts,c=hidden,s=s)
    ps=pred.split(lengths);ys=y.split(lengths)
    dp=torch.cat([ps[i+1]-ps[i] for i in range(0,2*b,2)])
    dy=torch.cat([ys[i+1]-ys[i] for i in range(0,2*b,2)])
    return (dp-dy).square().mean()
def native_loss(m,adapter,items,step):
    z,l,txt,g,st,*_=adapter.batch(items,seed_value=2026122102+step,crop=True)
    return MARDM.forward_loss(m,z,txt,l,geometry=g,contact_states=st,diffusion_objective="native")
def main():
    torch.set_num_threads(2);seed(CONFIG['seed']);verify();STORE.mkdir(parents=True,exist_ok=True);d='cuda:0'
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    adapter=Adapter(tr,emb,teacher,ae,mu,sd,d)
    pairs=dict(np.load(SOURCE_STORE/'paired_current.npz'))
    m=load_model(d);p=m.DiffMLPs.net.contact_embed.weight
    assert [n for n,v in m.named_parameters() if v.requires_grad]==['DiffMLPs.net.contact_embed.weight']
    # Exact zero-projection contract on the pretrained denoiser.
    x=torch.randn(12,512,device=d);t=torch.randint(50,(12,),device=d);c=torch.randn(12,m.DiffMLPs.net.cond_embed.in_features,device=d)
    s=torch.randn(12,56,device=d)
    with torch.no_grad():
        parity=float((m.DiffMLPs.net(x,t,c,s=s)-m.DiffMLPs.net(x,t,c)).abs().max())
    assert parity==0.,parity
    rng=np.random.default_rng(CONFIG['seed']);pool=entries(tr);cal=[]
    for j in range(8):
        ids=rng.integers(len(pool),size=CONFIG['native_batch'])
        nl=native_loss(m,adapter,[pool[i] for i in ids],j)
        gn=torch.autograd.grad(nl,p)[0].norm()
        pl=pair_loss(m,pairs,rng.integers(len(pairs['indices']),size=CONFIG['pair_batch']),d)
        gp=torch.autograd.grad(pl,p)[0].norm()
        cal.append(dict(native=float(nl),paired=float(pl),native_norm=float(gn),paired_norm=float(gp),ratio=float(gn/gp)))
    observed_ratio=float(np.median([r['ratio'] for r in cal]))
    # Keep the original objective coefficient fixed. Replaying calibration draws
    # preserves the original training RNG stream and records the changed gradient scale.
    coefficient=json.loads((SOURCE_HERE/'calibration.json').read_text())['coefficient']
    assert np.isfinite(coefficient) and coefficient>0
    dump(HERE/'calibration.json',dict(rows=cal,coefficient=coefficient,observed_median_ratio=observed_ratio,coefficient_source=str(SOURCE_HERE/'calibration.json'),baseline_max_abs_error=parity))
    opt=torch.optim.AdamW([p],lr=CONFIG['lr'],weight_decay=0.)
    log=[];seen=set();seenpair=set();start=time.time()
    for step in range(1,CONFIG['updates']+1):
        ix=rng.integers(len(pool),size=CONFIG['native_batch']);seen.update(map(int,ix))
        pi=rng.integers(len(pairs['indices']),size=CONFIG['pair_batch']);seenpair.update(map(int,pi))
        nl=native_loss(m,adapter,[pool[i] for i in ix],step+8)
        pl=pair_loss(m,pairs,pi,d)
        loss=nl+coefficient*pl
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_([p],CONFIG['clip']))
        if not np.isfinite(norm):raise RuntimeError('nonfinite gradient')
        opt.step()
        log.append(dict(step=step,native=float(nl.detach()),paired=float(pl.detach()),total=float(loss.detach()),grad_norm=norm,projection_norm=float(p.detach().norm())))
        if step in CONFIG['milestones']:
            path=STORE/f'projection_{step:05d}.pt'
            torch.save(dict(weight=p.detach().cpu(),step=step,coefficient=coefficient,optimizer=opt.state_dict()),path)
            dump(HERE/f'checkpoint_{step:05d}.json',dict(path=str(path),sha256=sha(path),step=step))
            with open(HERE/'training_log.jsonl','w') as f:
                for row in log:f.write(json.dumps(row)+'\n')
        if step%100==0:print('step',step,'native',log[-1]['native'],'paired',log[-1]['paired'],'seconds',round(time.time()-start),flush=True)
    dump(HERE/'training_manifest.json',dict(config=CONFIG,architecture='direct-only; MAR geometry active, contact residual bypassed',coefficient=coefficient,paired_cache=str(SOURCE_STORE/'paired_current.npz'),updates=len(log),
        native_pool_pairs=len(pool),native_unique_pairs=len(seen),native_unique_sources=len({tr['motions'][pool[i][0]]['src'] for i in seen}),
        paired_pool=len(pairs['indices']),paired_unique=len(seenpair),baseline_sha256=sha(CONFIG['baseline']),
        elapsed_seconds=time.time()-start,device=torch.cuda.get_device_name(0)))
if __name__=='__main__':main()
