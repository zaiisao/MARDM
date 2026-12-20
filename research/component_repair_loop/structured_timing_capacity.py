"""Separate per-example latent accessibility from shared-readout timing failure."""
from structured_posterior_fit import load_train, decode, observe_y, project, root_contract, predict
from physical_target_projected import decoder
from common import *
from diagnostics.motion_metrics import event_error


def main():
    torch.set_num_threads(2)
    d = device()
    ae = decoder().to(d)
    z = load_train(d, ae)
    model = torch.load(STORE/'structured_clearance_fit.pt', map_location=d, weights_only=True)
    rows = []
    for start in (0, 4):
        sl = slice(start, start+4)
        x, st, l, g = (z[k][sl] for k in ('x','states','length','geometry'))
        m, sd = z['m'], z['sd']
        fr = torch.arange(196,device=d)[None,None,:] < l[:,None,None]
        tok = torch.arange(49,device=d)[None,:,None] < l[:,None,None]//4
        f = torch.cat((z['hf'][sl],z['f'][sl],x),-1)
        with torch.no_grad():
            y0 = decode(ae,x,l)
            lo0,j0,b0,s0,t0,sw0,p0 = observe_y(y0,l,st,g,m,sd)
            initial = predict(f,model)*tok
            target = torch.where(st!=0,torch.zeros_like(lo0),lo0.clamp_min(0))
            interior = torch.zeros_like(st,dtype=torch.bool)
            interior[:,:,2:-2]=(st[:,:,:-4]==0)&(st[:,:,1:-3]==0)&(st[:,:,2:-2]==0)&(st[:,:,3:-1]==0)&(st[:,:,4:]==0)
            target = torch.where(interior,lo0.clamp_min(.05),target)
        raw = torch.nn.Parameter(initial.clone())
        opt = torch.optim.Adam([raw],lr=.003)
        dual = torch.zeros(4,device=d)

        def delta():
            v = raw*tok
            return v*(model['bound']/v.norm(dim=-1,keepdim=True).clamp_min(model['bound']))

        def evaluate(v):
            yy = project(root_contract(decode(ae,x+v,l),y0),y0,m,sd)
            lo,j,b,s,tr,sw,pen = observe_y(yy,l,st,g,m,sd)
            height = (torch.nn.functional.smooth_l1_loss(lo/.04,target/.04,reduction='none')*fr).sum((1,2))/fr.expand_as(lo).sum((1,2))
            df=fr[...,1:]&fr[...,:-1]
            temp=(((torch.diff(lo,dim=-1)-torch.diff(target,dim=-1))/.04).square()*df).sum((1,2))/df.expand_as(lo[...,:-1]).sum((1,2)).clamp_min(1)
            def rms(v):
                mask=fr[:,0]
                while mask.ndim<v.ndim: mask=mask.unsqueeze(-1)
                return ((v.square()*mask).sum(tuple(range(1,v.ndim)))/mask.expand_as(v).sum(tuple(range(1,v.ndim))).clamp_min(1)+1e-12).sqrt()
            constraints=torch.stack((rms(j[:,:,0:1]-j0[:,:,0:1])/.005-1,
              rms(j[:,:,[i for i in range(1,22) if i not in (7,8,10,11)]]-j0[:,:,[i for i in range(1,22) if i not in (7,8,10,11)]])/.005-1,
              (s/s0.clamp_min(1e-3)-1)/.05,(pen-p0)/.01-1),1)
            loss=(height+.25*temp+s/.1).mean()+(constraints.clamp_min(0).square()+dual*constraints.clamp_min(0)).mean(0).sum()
            return loss,constraints,lo,s

        def record(label,v):
            with torch.no_grad():
                _,con,lo,s=evaluate(v)
                for i,n in enumerate(l.tolist()):
                    ref=(st[i,:,:n]!=0).cpu().numpy()
                    pred=(lo[i,:,:n].abs()<=.04).cpu().numpy()
                    e,f1=event_error(ref,pred)
                    rows.append(dict(id=z['ids'][start+i],method=label,event_error_s=e,event_f1=f1,
                                     speed_cm_s=float(s[i]*100),baseline_speed_cm_s=float(s0[i]*100),
                                     constraints=con[i].tolist()))
        record('shared',initial)
        for step in range(200):
            loss,con,_,_=evaluate(delta())
            opt.zero_grad();loss.backward()
            if not torch.isfinite(raw.grad).all():raise RuntimeError('Nonfinite gradient')
            torch.nn.utils.clip_grad_norm_([raw],1.)
            opt.step()
            dual=(dual+.02*con.detach().mean(0)).clamp(0,50)
        record('individual',delta().detach())
    summary={label:{k:ci([r[k] for r in rows if r['method']==label and r[k] is not None])
                    for k in ('event_error_s','event_f1','speed_cm_s')}
             for label in ('shared','individual')}
    dump(HERE/'results/structured_timing_capacity.json',dict(cases=rows,summary=summary,
      scope='Eight training sources. Individual latent optimization is a feasibility diagnostic, not a generator or held-out result.'))
    print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
