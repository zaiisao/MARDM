"""Plot descriptive coverage of the fixed-plan physical residuals."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here=Path(__file__).parent
data=json.loads((here/'physical_residuals.json').read_text())['results']
stages=[('recorded','none'),('ae','none'),('proxy','0'),('proxy','12'),
        ('proxy','25'),('proxy','49'),('generated','none')]
names=[f'{kind}_state{s}' for kind in ('height','pitch') for s in range(7)]
names += [f'velocity_{regime}_{axis}' for regime in ('stick','slide','free') for axis in ('x','z')]
matrix=np.array([[data.get(f'{stage}|{t}|{name}',{}).get('coverage',np.nan)
                  for stage,t in stages] for name in names])
fig,ax=plt.subplots(figsize=(9,8))
im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='viridis')
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names,fontsize=8)
ax.set_xticks(range(len(stages)))
ax.set_xticklabels(['Recorded','AE','Proxy t=0','Proxy t=12','Proxy t=25','Proxy t=49','Generated'],rotation=30,ha='right')
ax.set_title('Fixed-plan central 95% Gaussian interval coverage')
fig.colorbar(im,ax=ax,label='Empirical coverage')
fig.tight_layout()
fig.savefig(here/'residual_coverage.png',dpi=160)
