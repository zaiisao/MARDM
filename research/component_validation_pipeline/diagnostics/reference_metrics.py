"""Recorded/AE movement and semantic controls under the same fixed plans."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP

@torch.inference_mode()
def main():
 device=seed_device();z=dict(np.load(STORE/'plans_24.npz'));rows=panel(24)
 ck=json.loads((HERE/'manifests/semantic_evaluator.json').read_text())['path']
 model=MotionCLIP(67);model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['contrast_model'])
 model.to(device).eval().requires_grad_(False)
 em=torch.tensor(json.loads((HERE/'manifests/eval_mean.json').read_text()),device=device,dtype=torch.float32)
 es=torch.tensor(json.loads((HERE/'manifests/eval_std.json').read_text()),device=device,dtype=torch.float32)
 ae=dict(np.load(STORE/'ae_motion_24.npz'))['motion'];res={}
 for name,xall in [('recorded_24',z['x']),('ae_24',ae)]:
  out=[]
  for start in range(0,24,4):
   sl=slice(start,start+4);x=torch.tensor(xall[sl],device=device);l=torch.tensor(z['lengths'][sl],device=device)
   g=torch.tensor(z['geometry'][sl]);s=torch.tensor(z['states'][sl]);m=torch.tensor(z['mean']);sd=torch.tensor(z['std'])
   cos=torch.nn.functional.cosine_similarity(model.encode_motion((x*sd.to(device)+m.to(device)-em)/es,l),
      model.encode_text([r['caption'] for r in rows[sl]]))
   mm=metrics(x.cpu(),l.cpu(),m,sd,g,s)
   out.extend(dict(source=start+i,text_cosine=float(cos[i]),**mm[i]) for i in range(len(l)))
  res[name]=out
 dump(STORE/'reference_metrics.json',res)
 print('reference metrics complete',flush=True)
if __name__=='__main__':main()
