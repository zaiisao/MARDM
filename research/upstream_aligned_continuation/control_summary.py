"""Paired comparison of the saved reconstruction control and physics update 25."""
import json,re
from .run import OUT,PANEL,compare,read
def main():
    control=OUT/'reconstruction_control'
    moving={r['source'] for r in json.loads(PANEL.read_text())['rows']
        if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    results={}
    for kind in ('raw','ema'):
        a=read(control/'results'/f'00025_{kind}.json.gz')
        b=read(OUT/'results'/f'00025_{kind}.json.gz')
        results[kind]=dict(all=compare(a,b),moving=compare(a,b,moving))
    (control/'physics_vs_control_25.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
