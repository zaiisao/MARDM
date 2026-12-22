"""External movement gate for the matched runner. Never restarts training."""
import argparse,json,os,signal,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    previous=set()
    for step in (1,5,10):
        f=a.out/f'{step:05d}_raw_paired.json'
        while True:
            try:os.kill(a.pid,0)
            except ProcessLookupError:return
            try:row=json.loads(f.read_text());break
            except (FileNotFoundError,json.JSONDecodeError):time.sleep(2)
        ratios={k:row['moving'][k]['ratio'] for k in ('root_speed_m_s','swing_speed_m_s')}
        flags={k for k,v in ratios.items() if v<.9}
        stop=any(v<.7 for v in ratios.values()) or bool(flags&previous)
        (a.out/f'{step:05d}_movement_gate.json').write_text(json.dumps(dict(ratios=ratios,stop=stop),indent=2))
        if stop:
            os.kill(a.pid,signal.SIGINT)
            return
        previous=flags
if __name__=='__main__':main()
