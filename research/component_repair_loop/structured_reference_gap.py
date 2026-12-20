"""Paired source-level timing comparison with the recorded-motion proxy ceiling."""
from structured_posterior_fit import load_train, decode, observe_y, project, root_contract, predict
from structured_nonlinear_features import expand
from physical_target_projected import decoder
from diagnostics.motion_metrics import event_error
from common import *


@torch.no_grad()
def main():
    torch.set_num_threads(2);d=device();ae=decoder().to(d);z=load_train(d,ae)
    model=torch.load(STORE/'structured_nonlinear_fit.pt',map_location=d,weights_only=True)
    refrows=read(HERE/'results/structured_reference_timing.json')['cases']
    assert z['ids']==[r['id'] for r in refrows]
    rows=[]
    for start in range(0,256,4):
        sl=slice(start,start+4)
        x,st,l,g=(z[k][sl] for k in ('x','states','length','geometry'))
        m,sd=z['m'],z['sd'];y0=decode(ae,x,l)
        f=expand(torch.cat((z['hf'][sl],z['f'][sl],x),-1),model)
        tok=torch.arange(49,device=d)[None,:,None]<l[:,None,None]//4
        y=project(root_contract(decode(ae,x+predict(f,model)*tok,l),y0),y0,m,sd)
        lo,*_=observe_y(y,l,st,g,m,sd)
        for i,n in enumerate(l.tolist()):
            n=n//4*4
            ref=(st[i,:,:n]!=0).cpu().numpy()
            e,f1=event_error(ref,(lo[i,:,:n].abs()<=.04).cpu().numpy())
            rows.append(dict(id=z['ids'][start+i],recorded=refrows[start+i]['recorded'],
                             ae=refrows[start+i]['ae'],generated=dict(event_error_s=e,event_f1=f1)))
    paired={}
    for other in ('recorded','ae'):
        paired[other]={k:ci([r['generated'][k]-r[other][k] for r in rows
            if r['generated'][k] is not None and r[other][k] is not None])
            for k in ('event_error_s','event_f1')}
    dump(HERE/'results/structured_reference_gap.json',dict(paired=paired,cases=rows,
         scope='Training-only, matched sampled posterior plans. Event comparisons use sources with defined events in both methods.'))
    print(json.dumps(paired),flush=True)


if __name__=='__main__':main()
