"""Hash retained generated arrays, Jacobian maps and animations."""
import json
from research.physical_likelihood_continuation.common import OUT,STORE,sha
paths=sorted((STORE/'generation').glob('*.npz'))+sorted((STORE/'jacobian/maps').glob('*.npz'))+sorted((STORE/'animations').glob('*.gif'))
(OUT/'ARTIFACT_MANIFEST.json').write_text(json.dumps([dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in paths],indent=2)+'\n')
