"""Confirm the frozen bilateral prior on the reserved B source split."""
from contact_joint_residual import *
from contact_prior import extract
def main():
 torch.set_num_threads(2)
 extract('confirmation_B')
 z=dict(np.load(STORE/'contact_confirmation_B.npz'))
 net=Joint();net.load_state_dict(torch.load(STORE/'contact_joint_residual.pt',weights_only=True));net.eval()
 gains=score(net,z)
 target=np.stack([stats(p,n) for p,n in zip(z['paths'],z['lengths'])])
 def measure(paths):return np.stack([np.mean([stats(p,n) for p in pp],0) for pp,n in zip(paths,z['lengths'])])
 a=np.abs(measure(sample(None,z))-target);b=np.abs(measure(sample(net,z))-target)
 names=['alternation','both_ground','left','right','switches','early_ground','middle_ground','late_ground']
 result=dict(development_checkpoint_sha256=sha(STORE/'contact_joint_residual.pt'),score_gain=ci(gains),
  discrepancy_change={k:ci(b[:,i]-a[:,i]) for i,k in enumerate(names)},
  scope='Reserved B sources; model-derived FFBS paths, not independent contact truth. Eight common-random-number samples per source.')
 result['gate_pass']=bool(result['score_gain']['ci95'][0]>0 and result['discrepancy_change']['alternation']['ci95'][1]<0 and all(v['ci95'][1]<=.05 for v in result['discrepancy_change'].values()))
 dump(STORE/'contact_joint_confirmation_B_cases.json',dict(gain=gains,baseline_error=a.tolist(),repair_error=b.tolist()))
 dump(HERE/'results/contact_joint_confirmation_B.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
