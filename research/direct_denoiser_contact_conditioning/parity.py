from research.direct_denoiser_contact_conditioning.evaluate import *
@torch.no_grad()
def main():
    torch.set_num_threads(2);seed(2026122107);d='cuda:0'
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    rows=json.loads((HERE/'panel_manifest.json').read_text())['rows'][:2]
    a=Adapter(va,emb,teacher,ae,mu,sd,d)
    z,l,txt,g,st,*_=a.batch([tuple(r['entry']) for r in rows])
    m=load_model(d);results={}
    for cfg in (1.,4.5):
        def sample(disable):
            torch.manual_seed(9812);torch.cuda.manual_seed_all(9812)
            priorities=torch.rand(len(l),int(l.max()),device=d)
            if disable:
                with patch.object(m,'direct_contact',lambda s,p:None):
                    return m.generate(txt,l,2,cfg,geometry=g,contact_states=st,initial_priorities=priorities)
            return m.generate(txt,l,2,cfg,geometry=g,contact_states=st,initial_priorities=priorities)
        a0=sample(True);a1=sample(False)
        results[str(cfg)]=float((a0-a1).abs().max())
        assert torch.equal(a0,a1),results
    dump(HERE/'generation_parity.json',dict(max_abs_error=results,sources=[r['source'] for r in rows],mar_steps=2))
if __name__=='__main__':main()
