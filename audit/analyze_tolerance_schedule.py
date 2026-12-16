"""Audit the saved J3 tolerance schedule/checkpoints; no model updates."""
import hashlib,json,subprocess
from pathlib import Path
import torch
from models.foot_contact import load_posterior

root=Path('/disk4/jaehoon/physmard_scheme1_joint_training_20261216/J3')
p3='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt'
model,_,sha=load_posterior(p3,'cpu')
values={}
for step in (0,100,300,1000):
 ck=torch.load(root/f'checkpoint_{step:06d}.pt',map_location='cpu',weights_only=False)
 model.load_state_dict(ck['posterior'],strict=True)
 values[str(step)]={k:float(v) for k,v in model.scales().items()}
log=[json.loads(line) for line in (root/'training.jsonl').read_text().splitlines()]
source=subprocess.check_output(['git','-C','/home/sogang/jaehoon/MARDM','show','81f79751c82727d753ac532c9cec7a2c4c0ce9f9:experiments/scheme1_joint_training/train_scheme1.py'],text=True)
cfg=json.loads((root/'configuration.json').read_text())
manifest=json.loads((root/'manifest.json').read_text())
out={'checkpoint':str(root/'checkpoint_001000.pt'),'checkpoint_sha256':hashlib.sha256((root/'checkpoint_001000.pt').read_bytes()).hexdigest(),
 'P3_initial_checkpoint_sha256':sha,'tolerance_values_by_checkpoint_step':values,
 'tolerance_absolute_and_relative_percent_change_step0_to_1000':{k:{'absolute':values['1000'][k]-values['0'][k],
    'relative_percent':100*(values['1000'][k]-values['0'][k])/max(abs(values['0'][k]),1e-30)} for k in values['0']},
 'logged_tolerance_values_by_step':{str(r['step']):r['tolerance_scales'] for r in log},
 'historical_scheme1':{'optimizer':manifest['optimizer'],'learning_rates':manifest['learning_rates'],
    'tolerances_requires_grad_before_first_update':"all posterior parameters requires_grad_(joint) before the loop; J3 joint=True",
    'lr_warmup':'all optimizer groups linearly ramp as min(1, step/75) immediately before optimizer.step; no tolerance freeze',
    'config':cfg},
 'new_train_physmard':{'parameter_groups':{'generator':1e-4,'geometry_posterior':1e-5,'geometry_population':1e-5,'contact_prior':1e-5,'physical_tolerances':1e-6},
    'schedule':'parameters enabled before optimizer construction; no warmup/freeze scheduler in train_physmard.py'},
 'manuscript_source_note':{'available_pdf':'repository PDF is identified by prior workspace audit as an earlier 27-page draft, not the later authoritative manuscript',
    'available_draft':'Sec. 6.3 treats physical tolerances as calibrated constants; ordered procedure fits calibration before generator training; no Scheme 1 numeric tolerance warmup/freeze is specified in that PDF',
    'other_workspace_recommendation':'later reconciliation notes recommend smaller posterior LR and tolerance warmup/freeze, but do not define an executable schedule'},
 'historical_vs_new_schedule_preserved':False}
Path('audit/results/tolerance_schedule.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
