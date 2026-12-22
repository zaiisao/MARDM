"""Exact continuation control: same native loss and runner, coefficient zero."""
import argparse
from pathlib import Path
import torch
from . import run

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:2')
    a=p.parse_args()
    d=torch.device(a.device)
    if d.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
    run.OUT=Path(__file__).resolve().parent/'reconstruction_control'
    run.STORE=Path('/disk1/jaehoon/upstream_reconstruction_control_20261222')
    run.OUT.mkdir(parents=True,exist_ok=True)
    if (run.OUT/'preflight.json').exists():raise RuntimeError('Control already initialized; inspect existing results')
    run.write(run.OUT/'preflight.json',dict(coefficient=0.,
        source='../preflight.json',control='Native reconstruction only; frozen contact conditioning retained. Same runner, seed, schedule, optimizer, milestones and stop gates.'))
    s=run.Setup(d,0.)
    run.train(s,0.,d)
if __name__=='__main__':main()
