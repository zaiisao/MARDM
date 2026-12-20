"""Versioned opt-in loader for the validated event-local P0 adapter."""
from pathlib import Path
import hashlib,json,torch
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from event_plan import install

def load(device, manifest=None):
    manifest = Path(manifest) if manifest else Path(__file__).with_suffix(".json")
    spec = json.loads(manifest.read_text())
    path = Path(spec["checkpoint"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Event adapter checksum mismatch")
    return torch.load(path, map_location=device, weights_only=True)
