"""Write one canonical P2000 prediction cohort map for all GPU arm replays."""
import csv, json, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"research/five-objective-gradient-correction"))
import run_continuation as rc

def main():
    device=torch.device('cuda:0');torch.cuda.set_device(device);torch.set_num_threads(2)
    panel_file=Path('/disk2/janine/mardm_five_objective_continuation/panels.pt')
    payload=torch.load(panel_file,map_location='cpu',weights_only=False)
    _,ae,post,model,_,_,_,mean,std,*_=rc.load_components(device)
    summary={}
    for name,seed in (('fixed',736907),('unseen',821133)):
        p=payload['panels'][name]
        batch=(p['captions'],p['motion'].to(device),p['lengths'].to(device),p['batch_sha256'])
        context=(p['latent'].to(device),p['text'].to(device),p['geometry'].to(device),p['states'].to(device),p['times'].to(device),p['lengths'].to(device))
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        result=rc.eval_panel(model,ae,post,batch,context,mean,std,p['source_indices'])
        rows=result.pop('edge_rows');result.pop('objective_masks',None);result.pop('prediction_x4',None)
        out=Path('/disk2/janine/mardm_five_objective_continuation')/f'common_baseline_{name}_edges.csv'
        with out.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        summary[name]={'batch_sha256':p['batch_sha256'],'rows':len(rows),'source_count':len(p['source_indices']),
            'forward_seed':seed,'edge_csv':str(out),'summary':result}
    out=Path('/disk2/janine/mardm_five_objective_continuation/common_baseline.json')
    out.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{'batch_sha256':v['batch_sha256'],'rows':v['rows'],'source_count':v['source_count']} for k,v in summary.items()},indent=2))
if __name__=='__main__':main()
