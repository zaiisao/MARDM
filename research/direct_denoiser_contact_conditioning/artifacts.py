"""Index server artifacts and summarize supplementary feasible-plan pairs."""
from research.direct_denoiser_contact_conditioning.prepare import *
from research.direct_denoiser_contact_conditioning.analyze import ci,paired
def main():
    a=json.loads((HERE/'feasible_00000.json').read_text())
    b=json.loads((HERE/'feasible_02000.json').read_text())
    summary={}
    for mode in ('reversed','mirrored'):
        x=[r for r in a if r['mode']==mode];y=[r for r in b if r['mode']==mode]
        summary[mode]=dict(baseline=ci([r['directional'] for r in x]),candidate=ci([r['directional'] for r in y]),delta=paired(x,y,'directional'))
    dump(HERE/'feasible_summary.json',summary)
    files=[STORE/'paired_current.npz',*sorted(STORE.glob('projection_*.pt')),*sorted((STORE/'generation').glob('*.npz'))]
    files += [OLD/'paired_local_train.npz',Path(__import__('research.direct_denoiser_contact_conditioning.train',fromlist=['CONFIG']).CONFIG['baseline']),AE,BASE,P0,C1,C2]
    dump(HERE/'artifact_manifest.json',dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files],
      dependencies='MARDM environment, HumanML3D raw motions and cached text embeddings; frozen AE, generator, Arm C and historical paired cache',
      generation='world-coordinate correct-plan arrays; baseline first three batches, candidate all batches; GIFs in figures'))
if __name__=='__main__':main()
