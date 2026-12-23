import csv,json,math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent/'results'
dat=np.load(ROOT/'paired_residuals.npz')
meta=json.loads((ROOT/'metadata.json').read_text())
CHECKS=meta['checkpoints']; TS=range(50); COMPS=('height','pitch','penetration','velocity')
S={k:float(meta['base_sd'][k])**2 for k in COMPS}
base={'height':'contact_height_sd','pitch':'flat_pitch_sd','penetration':'contact_height_sd','velocity':'stick_speed_sd'}

def get(ck,sp,t,c,side): return np.asarray(dat[f'{ck}_{sp}_{t}_{c}_{side}'],dtype=np.float64)
def moments(r,h):
    d=r.shape[1]; e=h-r
    mu_r=r.mean(0); mu_h=h.mean(0); b=e.mean(0)
    rc=r-mu_r; hc=h-mu_h; ec=e-b
    covr=rc.T@rc/len(r); covh=hc.T@hc/len(h); vc=ec.T@ec/len(e); mse=e.T@e/len(e)
    W=((rc.T@hc)/len(r))@np.linalg.pinv(covh+1e-12*np.eye(d),rcond=1e-10); a=mu_r-W@mu_h
    ea=r-(a+h@W.T); vcnd=ea.T@ea/len(ea)
    return {'n':len(r),'d':d,'mu_r':mu_r,'mu_h':mu_h,'bias':b,'vcent':vc,'mse':mse,'W':W,'a':a,'vcond':vcnd,'affbias':ea.mean(0)}
def cov2(M,d):
    if d==1: return np.asarray([[max(float(M.reshape(-1)[0]),1e-12)]])
    return (float(np.trace(M))/d)*np.eye(d)
def invlogdet(C):
    C=(C+C.T)*.5
    eig=np.linalg.eigvalsh(C)
    if eig.min()<=1e-12: C=C+np.eye(len(C))*(1e-12-eig.min()+1e-12)
    return np.linalg.inv(C),np.linalg.slogdet(C)[1],C

# Fit all candidate parameters on training split separately for each saved checkpoint.
fits={}
for ck in CHECKS:
    fits[str(ck)]={}
    global_num=0.0; global_den=0.0
    for c in COMPS:
        ms={t:moments(get(ck,'train',t,c,'r'),get(ck,'train',t,c,'h')) for t in TS}
        d=ms[0]['d']; basecov=S[c]*np.eye(d)
        # MLE global alpha=1/c for proportional tau_t*S, under expected noisy-observation likelihood.
        sched=np.exp(np.asarray(meta['posterior_log_variance_clipped'],dtype=np.float64)) if 'posterior_log_variance_clipped' in meta else None
        if sched is None:
            # Exact schedule exported from the current 50-step DDPM, supplied below by collector metadata.
            raise RuntimeError('missing current diffusion variance schedule in metadata')
        numerator=sum(m['n']*np.trace(np.linalg.solve(basecov,m['mse']+basecov))/sched[t] for t,m in ms.items())
        denominator=sum(m['n']*d for m in ms.values())
        c_pidm=denominator/numerator
        global_num+=numerator; global_den+=denominator
        total_n=sum(m['n'] for m in ms.values())
        qsum=sum(m['n']*(m['mse']+basecov) for m in ms.values())
        var_const=max(float(np.trace(qsum)/total_n/d),1e-12)
        fits[str(ck)][c]={'c_pidm':float(c_pidm),'var_const':var_const,'by_t':{str(t):{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in m.items()} for t,m in ms.items()}}
    fits[str(ck)]['c_pidm_global']=float(global_den/global_num)

# Evaluate each fit/checkpoint against each held-out checkpoint's validation data.
rows=[]; models=('pidm','constant','additive','affine')
for fitck in CHECKS:
 for evalck in CHECKS:
  for c in COMPS:
   d=1 if c!='velocity' else 2; basecov=S[c]*np.eye(d)
   for t in TS:
    fm=fits[str(fitck)][c]['by_t'][str(t)]
    trm={k:np.asarray(fm[k],dtype=np.float64) for k in ('vcent','mse','W','a','vcond','bias')}
    for model in models:
     if model=='pidm': cov=(float(np.exp(meta['posterior_log_variance_clipped'][t]))/fits[str(fitck)]['c_pidm_global'])*basecov
     elif model=='constant': cov=fits[str(fitck)][c]['var_const']*np.eye(d)
     elif model=='additive': cov=basecov+trm['vcent']
     else: cov=basecov+trm['vcond']
     inv,ld,cov=invlogdet(cov)
     r=get(evalck,'val',t,c,'r'); h=get(evalck,'val',t,c,'h')
     if model=='affine': m=trm['a'][None,:]+h@trm['W'].T
     else: m=h
     e=r-m; n=len(e)
     nll=.5*(d*math.log(2*math.pi)+ld+np.einsum('ni,ij,nj->n',e,inv,e)+np.trace(inv@basecov))
     msq=float((np.einsum('ni,ij,nj->n',e,inv,e).mean()+np.trace(inv@basecov))/d)
     signed=e.mean(0)
     var=np.diag(np.cov(e,rowvar=False,bias=True)) if d>1 else np.asarray([float(e.var())])
     threshold=3.841458820694124 if d==1 else 5.991464547107979
     clean=cov-basecov
     ev,_,clean=invlogdet(clean) if np.linalg.eigvalsh((clean+clean.T)*.5).min()>1e-12 else (None,None,None)
     if ev is not None:
      qclean=np.einsum('ni,ij,nj->n',e,ev,e)
      clean_cov95=float((qclean<=threshold).mean())
      sd_clean=np.sqrt(np.maximum(np.diag(clean),1e-12))
      absz=np.abs(e/sd_clean)
      tail2=float((absz>2).mean()); tail3=float((absz>3).mean())
     else: clean_cov95=None; tail2=None; tail3=None
     row={'fit_checkpoint':fitck,'eval_checkpoint':evalck,'component':c,'timestep':t,'model':model,'n_active_vectors':n,'n_active_scalars':n*d,'nll_per_active_scalar':float(nll.mean()/d),'standardized_second_moment':msq,'signed_bias_norm':float(np.linalg.norm(signed)),'signed_bias_components':json.dumps(signed.tolist()),'residual_variance_per_dim':json.dumps(var.tolist()),'tail_coverage95_clean':clean_cov95,'abs_z_gt2_fraction_clean':tail2,'abs_z_gt3_fraction_clean':tail3}
     rows.append(row)

(ROOT/'fitted_parameters.json').write_text(json.dumps({'fits':fits,'schedule':meta['posterior_log_variance_clipped']},indent=2)+'\n')
with (ROOT/'heldout_cross_checkpoint.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('wrote',ROOT/'heldout_cross_checkpoint.csv','rows',len(rows))
for m in models:
 v=[r['nll_per_active_scalar'] for r in rows if r['model']==m and r['fit_checkpoint']==r['eval_checkpoint']]
 print(m,'diag mean heldout nll/scalar',float(np.mean(v)))
