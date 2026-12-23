"""Publish completed matched milestones. Invoke with --push to publish to origin."""
import argparse,gzip,json,subprocess,time,sys
from pathlib import Path
ARMS=['control','c_0.0001','c_0.001','c_0.01']
STEPS=[100,500,1000,5000]
HERE=Path(__file__).resolve().parent
def run(*args):
    subprocess.run([sys.executable,*map(str,args)],check=True)
def git(*args):
    return subprocess.run(['git',*args],check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--push',action='store_true');a=p.parse_args()
    results=HERE/'results';results.mkdir(exist_ok=True)
    for step in STEPS:
        def resolved(arm):
            f=a.root/arm/'failure.json'
            return ((a.root/arm/f'metrics_{step:04d}.json').exists() and
                    (a.root/arm/f'grad_{step:04d}.json').exists()) or (
                    f.exists() and json.loads(f.read_text())['failed_update']<=step)
        while not all(resolved(arm) for arm in ARMS):
            time.sleep(30)
        run(HERE/'analyze.py','--root',a.root,'--out',results)
        run(HERE/'report.py','--root',a.root,'--results',results)
        for arm in ARMS:
            (results/f'config_{arm}.json').write_text((a.root/arm/'config.json').read_text())
            with gzip.open(results/f'training_{arm}.jsonl.gz','wt') as out:
                with (a.root/arm/'training.jsonl').open() as src:
                    for i,line in enumerate(src):
                        if i>=step:break
                        out.write(line)
        for arm in ARMS:
            f=a.root/arm/'failure.json'
            if f.exists():(results/f'failure_{arm}.json').write_text(f.read_text())
        if step in (100,5000):
            run(HERE/'render.py','--root',a.root,'--out',HERE/'videos','--step',step)
        if a.push:
            git('add',str(HERE))
            status=subprocess.run(['git','diff','--cached','--quiet']).returncode
            if status==1:
                git('commit','-m',f'Publish matched PIDM results through update {step}')
                git('push','origin','research/human-rewrite-gradient-conflict')
        print(f'published milestone {step}',flush=True)
if __name__=='__main__':main()
