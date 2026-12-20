"""Ground-preserving Xsens-to-HumanML3D foot retarget for evaluation only.

Uniform leg scale maps the source skeleton to HumanML3D leg length. The toe
segment is then mapped to the target foot length, retaining its direction.
No per-frame or per-sequence vertical floor subtraction is performed.
"""
import json,sys
from pathlib import Path
import numpy as np
import torch
from research.region_balanced_contact_training.train import STORE
from research.fixed_geometry_contact.train_and_eval_abc import DATA_ROOT

UP='/disk4/jaehoon/physmard_sensor_research/UnderPressure'
SOURCE='/disk3/jaehoon/underpressure_supervised_20261220/dataset_20hz.pt'

def main():
    sys.path.insert(0,UP)
    import data
    torch.set_num_threads(2)
    ids=(DATA_ROOT/'train.txt').read_text().splitlines()
    lengths=[]
    for mid in ids:
        p=DATA_ROOT/'new_joints'/f'{mid.strip()}.npy'
        if not p.exists():continue
        j=torch.from_numpy(np.load(p)).float()
        lengths.append(torch.stack([(j[:,a]-j[:,b]).norm(dim=-1).mean()
             for a,b in ((4,1),(7,4),(5,2),(8,5),(10,7),(11,8))]))
        if len(lengths)==100:break
    target=torch.stack(lengths).median(0).values
    target_leg=float(target[:4].sum()/2)
    target_foot=target[4:]
    scales={}
    for subject in [f'S{i}' for i in range(1,11)]:
        file=sorted(data.Subject.parse(subject).preprocessed_files())[0]
        sk=torch.load(file,map_location='cpu',weights_only=False)['skeleton'][0].float()
        def bone(a,b):return float((sk[data.TOPOLOGY.index(a)]-sk[data.TOPOLOGY.index(b)]).norm())
        leg=sum(bone(a,b) for a,b in [('left_knee','left_hip'),('left_ankle','left_knee'),
                    ('right_knee','right_hip'),('right_ankle','right_knee')])/2
        foot=[bone('left_foot','left_ankle'),bone('right_foot','right_ankle')]
        scales[subject]=dict(leg_scale=target_leg/leg,source_leg_m=leg,
          toe_scale=[float(target_foot[i])/foot[i] for i in range(2)],source_foot_m=foot)
    dataset=torch.load(SOURCE,map_location='cpu',weights_only=False)
    for rows in dataset.values():
        for w in rows:
            sc=scales[w['subject']];ank=w['ankle'];toe=w['toe']
            w['ankle']=ank*sc['leg_scale']
            w['toe']=w['ankle']+(toe-ank)*sc['toe_scale'][w['side']]
    STORE.mkdir(parents=True,exist_ok=True)
    torch.save(dataset,STORE/'underpressure_retargeted.pt')
    out=dict(source=SOURCE,target_reference='median of first 100 available HumanML3D training skeletons',
      target_leg_m=target_leg,target_foot_m=target_foot.tolist(),subjects=scales,
      convention='Y-up cache, scale about ground y=0; no floor re-estimation. Toe direction retained, ankle position scaled with leg length. Stairs retain local elevations but global zero is not a valid local floor.')
    (Path(__file__).parent/'retarget_manifest.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
