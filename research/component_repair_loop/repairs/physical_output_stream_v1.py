"""Checksum-verified, opt-in physical output-stream readout."""
from pathlib import Path
import hashlib,json,sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from physical_output_stream import install

def load(device):
 spec=json.loads(Path(__file__).with_suffix('.json').read_text())
 path=Path(spec['checkpoint'])
 if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:
  raise ValueError('Physical output readout checksum mismatch')
 return torch.load(path,map_location=device,weights_only=True)
