"""Verify offline signed residual NLL against the production likelihood."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from models.PhysMARD import PhysMARD
from models.foot_contact.inference import recover_world_joints
def main():
 z=dict(np.load(STORE/'plans_24.npz'));sc=json.loads((STORE/'scales_24.json').read_text())
 x=torch.tensor(z['x'][:4]);l=torch.tensor(z['lengths'][:4]);g=torch.tensor(z['geometry'][:4]);s=torch.tensor(z['states'][:4])
 j=recover_world_joints(x,l,torch.tensor(z['mean']),torch.tensor(z['std']))
 terms=PhysMARD.contact_sticking_residual(j,g,s,l,contact_calibration=sc,return_terms=True)
 prod=float(sum(terms[k] for k in ('height_nll','pitch_nll','velocity_nll')).sum())
 a=np.load(STORE/'recorded_24.npz')['observations'];a=a[(a[:,0]<4)&(a[:,1]<10)]
 v,mu,sd=a[:,3],a[:,4],a[:,5]
 diag=float((.5*((v-mu)/sd)**2+np.log(sd)+.5*np.log(2*np.pi)).sum())
 result=dict(production_sum=prod,diagnostic_sum=diag,absolute_difference=abs(prod-diag),sources=4)
 assert np.isclose(prod,diag,rtol=1e-5,atol=1e-3)
 dump(HERE/'results'/'physical_parity.json',result)
if __name__=='__main__':main()
