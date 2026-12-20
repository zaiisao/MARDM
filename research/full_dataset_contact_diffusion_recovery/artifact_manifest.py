"""Hash retained generated motions, animations, and final resumable state."""
import json
from research.full_dataset_contact_diffusion_recovery.common import STORE,OUT,sha
files=sorted((STORE/'generation').glob('*.npz'))+sorted((STORE/'animations').glob('*.gif'))+[STORE/'resume.pt']
rows=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files]
(OUT/'ARTIFACT_MANIFEST.json').write_text(json.dumps(rows,indent=2)+'\n')
