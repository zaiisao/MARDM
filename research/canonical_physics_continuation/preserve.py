"""Preserve atomic resume snapshots by hard link on the same filesystem."""
import argparse,os,time,json
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--store',type=Path,required=True);p.add_argument('--pid',type=int,required=True)
a=p.parse_args();last=None
while True:
    source=a.store/'resume.pt'
    try:
        stat=source.stat()
        ident=(stat.st_dev,stat.st_ino)
        if ident!=last:
            temp=a.store/'snapshot_link.tmp'
            try:os.link(source,temp)
            except FileExistsError:
                temp.unlink();os.link(source,temp)
            ck=torch.load(str(temp),map_location='cpu',weights_only=False,mmap=True)
            step=ck['step'];del ck
            dest=a.store/f'milestone_{step:05d}.pt'
            if not dest.exists():os.replace(temp,dest)
            else:temp.unlink()
            last=ident
            print('preserved',step,dest,flush=True)
            if step>=5000:break
    except FileNotFoundError:pass
    try:os.kill(a.pid,0)
    except ProcessLookupError:break
    time.sleep(2)
