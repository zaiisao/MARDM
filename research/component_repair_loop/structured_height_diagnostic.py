"""Audit grounded-threshold errors on cached training outputs without new sampling."""
from structured_posterior_fit import load_train, decode, observe_y, project, root_contract, predict
from physical_target_projected import decoder
from native_absolute_event_fit import height_features
from common import *
from diagnostics.motion_metrics import event_error


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    d = device()
    ae = decoder().to(d)
    z = load_train(d, ae)
    model = torch.load(STORE/'structured_speed_fit.pt', map_location=d, weights_only=True)
    rows = []
    for start in range(0, 256, 4):
        sl = slice(start, start+4)
        x, st, l, g = (z[k][sl] for k in ('x','states','length','geometry'))
        m, sd = z['m'], z['sd']
        y0 = decode(ae,x,l)
        lo0,*_ = observe_y(y0,l,st,g,m,sd)
        f = torch.cat((z['hf'][sl],z['f'][sl],x),-1)
        mask = torch.arange(49,device=d)[None] < l[:,None]//4
        y = project(root_contract(decode(ae,x+predict(f,model)*mask[...,None],l),y0),y0,m,sd)
        lo,*_ = observe_y(y,l,st,g,m,sd)
        for i,n in enumerate(l.tolist()):
            ref = (st[i,:,:n]!=0).cpu().numpy()
            entry = dict(id=z['ids'][start+i])
            for label,low in [('baseline',lo0),('speed',lo)]:
                grounded = (low[i,:,:n].abs()<=.04).cpu().numpy()
                timing,f1 = event_error(ref,grounded)
                entry[label] = dict(event_error=timing,event_f1=f1,
                    false_ground=float(grounded[~ref].mean()) if (~ref).any() else None,
                    missed_ground=float((~grounded)[ref].mean()) if ref.any() else None)
            rows.append(entry)
    summary = {label:{k:ci([r[label][k] for r in rows if r[label][k] is not None])
                for k in ('event_error','event_f1','false_ground','missed_ground')}
                for label in ('baseline','speed')}
    dump(HERE/'results/structured_height_diagnostic.json',dict(n=len(rows),summary=summary,cases=rows,
        scope='Training-only exploratory diagnostic, fixed 4 cm grounded proxy.'))
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
