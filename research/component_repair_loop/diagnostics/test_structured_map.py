"""Check the diagnostic MAP implementation against exhaustive enumeration."""
import itertools
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from structured_map_timing import viterbi
import torch


def main():
    torch.manual_seed(19)
    init=torch.randn(2,3,dtype=torch.float64)
    frame=torch.randn(2,4,3,dtype=torch.float64)
    edge=torch.randn(2,3,3,3,dtype=torch.float64)
    lengths=torch.tensor([4,2])
    paths,scores=viterbi(init,frame,edge,lengths)
    for row,n in enumerate(lengths.tolist()):
        candidates=[]
        for path in itertools.product(range(3),repeat=n):
            value=init[row,path[0]]+frame[row,0,path[0]]
            for i in range(1,n):
                value=value+edge[row,i-1,path[i-1],path[i]]+frame[row,i,path[i]]
            candidates.append((float(value),path))
        score,path=max(candidates)
        assert abs(scores[row]-score)<1e-10
        assert tuple(paths[row,:n].tolist())==path
    print('PASS exhaustive MAP, unequal lengths')


if __name__=='__main__':main()
