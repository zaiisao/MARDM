"""Render preselected action examples with matched native sampling streams."""
import argparse,json,re
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from physmard_direct_profile import load_canonical_profile,generator_trainable_names
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE
from research.physics_ready_contract.calibrate import CACHE
from verification.direct_consolidation.archived_metrics import BONES
from utils.motion_process import recover_from_ric
from research.canonical_corrected_training.train import STORE,OUT
from research.physics_ready_contract.adapter import DATA

def render(worlds,states,source,path):
    allw=np.concatenate(worlds);center=allw[:,0].mean(0);frames=[]
    for t in range(0,len(states.T),2):
        im=Image.new('RGB',(400*len(worlds),360),'white');d=ImageDraw.Draw(im)
        for j,(name,w) in enumerate(zip(('baseline','selected'),worlds)):
            x=j*400
            d.text((x+8,5),f'{source} {name} frame {t}',fill='black')
            def full(p):return (x+200+int((p[0]-center[0])*90),235-int(p[1]*90))
            d.line((x+5,235,x+395,235),fill='gray')
            for a,b in BONES:d.line((full(w[t,a]),full(w[t,b])),fill='#245687',width=3)
            d.text((x+8,245),f'Feet, plan L/R {states[:,t].tolist()}',fill='black')
            root=w[t,0]
            def foot(p):return (x+200+int((p[0]-root[0])*190),340-int(p[1]*190))
            d.line((x+5,340,x+395,340),fill='gray')
            for a,b,c in ((7,10,'red'),(8,11,'blue')):d.line((foot(w[t,a]),foot(w[t,b])),fill=c,width=4)
        frames.append(im)
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=100,loop=0)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--baseline');p.add_argument('--kind',default='raw')
    p.add_argument('--device',default='cuda:0');a=p.parse_args()
    d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2)
    m,ae,teacher,_=load_canonical_profile(device=d);m.encode_text=lambda x:x;m.eval()
    names=generator_trainable_names(m);named=dict(m.named_parameters())
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    assert list(names)==ck['names']
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    panel=json.loads(PANEL.read_text())['rows'];chosen={}
    patterns={'standing':r'\bstand|standing','walking':r'walk','running':r'run|jog',
              'jumping':r'jump|hop','sliding':r'slid|shuffl'}
    for category,pat in patterns.items():
        for i,r in enumerate(panel):
            if re.search(pat,r['caption'],re.I) and i not in chosen.values():
                chosen[category]=i;break
    initial={};final={}
    for stage in ('initial','selected'):
        if stage=='initial' and a.baseline:
            base=torch.load(a.baseline,map_location='cpu',weights_only=False,mmap=True)
            assert base['names']==list(names)
            for n,v in zip(names,base['raw']):named[n].copy_(v)
            del base
        if stage=='selected':
            for n,v in zip(names,ck[a.kind]):named[n].copy_(v)
        dest=initial if stage=='initial' else final
        for start in sorted({i//4*4 for i in chosen.values()}):
            batch=panel[start:start+4]
            with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as f:
                lens=torch.as_tensor(f['lengths'],device=d).long()
                st=torch.as_tensor(f['states'],device=d).long()
            l=lens//4;g=teacher.smpl_mean.reshape(1,12).expand(len(batch),-1)
            txt=emb[[r['entry'][1] for r in batch]].to(d,dtype=torch.float32)
            torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
            pri=torch.rand(len(batch),int(l.max()),device=d)
            z=m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=pri)
            w=recover_from_ric(ae.decode_for_valid_lengths(z,l)*sd+mu,22)
            for i in chosen.values():
                if i//4*4==start:
                    j=i-start;L=int(lens[j]);dest[i]=(w[j,:L].cpu().numpy(),st[j,:,:L].cpu().numpy())
    output=STORE/'animations';output.mkdir(exist_ok=True)
    from physmard_direct_profile import sha256
    manifest=[]
    for category,i in chosen.items():
        f=output/f'{category}_{panel[i]["source"]}.gif'
        render([initial[i][0],final[i][0]],initial[i][1],panel[i]['source'],f)
        manifest.append(dict(category=category,source=panel[i]['source'],path=str(f),sha256=sha256(f)))
    (OUT/'animations.json').write_text(json.dumps(dict(checkpoint=a.checkpoint,baseline=a.baseline or 'original direct-only',kind=a.kind,
        selection='first caption regex match in fixed panel; no performance selection',artifacts=manifest),indent=2)+'\n')
if __name__=='__main__':main()
