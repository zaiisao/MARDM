"""Inventory server assets and package compact reproducibility artifacts."""
import argparse,hashlib,json,zipfile
from pathlib import Path
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--external',required=True);p.add_argument('--experiment',required=True);a=p.parse_args()
 ext=Path(a.external);out=Path(a.experiment)
 assets=list((ext/'J3').glob('checkpoint_*.pt'))+list((ext/'evaluation').rglob('*.npz'))+list((ext/'visuals').rglob('*.mp4'))
 inventory=[{'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)} for f in sorted(assets)]
 (out/'results/server_assets.json').write_text(json.dumps(inventory,indent=2)+'\n')
 vm=ext/'visuals/manifest.json'
 if vm.exists():(out/'results/visual_manifest.json').write_text(vm.read_text())
 archive=out/'compact_results.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for f in sorted(out.rglob('*')):
   if f.is_file() and f!=archive and '__pycache__' not in f.parts:
    z.write(f,f.relative_to(out))
if __name__=='__main__':main()
