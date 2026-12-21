"""Paired source-level coordination and response contrasts."""
import json
from research.physical_likelihood_continuation.common import OUT,ROOT,STORE,sha
from research.physical_likelihood_continuation.prepare_results import boot
c=json.loads((OUT/'coordination.json').read_text())
a,b=c['Physical'],c['Reconstruction']
res={'coordination_physical_minus_reconstruction':{}}
for k in ('cancellation','root_speed','relative_speed','foot_speed'):
    res['coordination_physical_minus_reconstruction'][k]=boot([a[i][k]-b[i][k] for i in sorted(a.keys()&b.keys())
        if a[i][k] is not None and b[i][k] is not None])
base=json.loads((ROOT/'research/full_dataset_contact_diffusion_recovery/responses_10000_cfg1_n18.json').read_text())
cur=json.loads((OUT/'RESPONSES.json').read_text())
res['response_projection_change']={}
for k in cur:
    x={r['index']:r for r in base[k]};y={r['index']:r for r in cur[k]['rows']}
    res['response_projection_change'][k]=boot([y[i]['projection']-x[i]['projection'] for i in sorted(x.keys()&y.keys())
        if x[i]['projection'] is not None and y[i]['projection'] is not None])
(OUT/'COORDINATION_COMPARISON.json').write_text(json.dumps(res,indent=2)+'\n')
