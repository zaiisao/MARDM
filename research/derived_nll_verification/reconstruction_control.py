"""Exactly 25 reconstruction-only updates on the pinned initialization.
No automatic git writes, coefficient calibration, or training beyond this run.
"""
import argparse
import contextlib
import json
import re
from pathlib import Path
import numpy as np
import torch
from models.derived_nll import derived_nll
from physmard_direct_profile import verify_dependencies, sha256
from research.upstream_aligned_continuation.run import (
    Setup, schedule, evaluate, compare, read, load_semantic, PANEL, CACHE, DATA,
    atomic, write,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:2')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    d = torch.device(args.device)
    if d.type != 'cuda' or d.index is None or not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    verify_dependencies([DATA/'Mean.npy', DATA/'Std.npy', CACHE/'caption_embs.pt',
        Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')])
    s = Setup(d, 0.)
    s.mode()
    m, params = s.m, s.params
    assert all(not p.requires_grad for mod in (s.ae, s.teacher, s.prior, m.clip_model)
               for p in mod.parameters())
    schedule_batches = schedule(s.tr, 2, 16)
    epoch, offset = 2, 2964
    assert offset < len(schedule_batches)
    opt = torch.optim.AdamW(params, lr=2e-5, betas=(.9,.99), weight_decay=0.)
    ema = [p.detach().clone() for p in params]
    semantic = load_semantic(d)
    moving = {r['source'] for r in json.loads(PANEL.read_text())['rows']
              if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn', r['caption'], re.I)}
    write(out/'config.json', dict(base='5ce1c10abc9459238de8451e5a6545b940c003df',
        objective='conditional_ddpm_vlb_only_physical_diagnostic',
        seed=3407, batch=16, offset=2964, epoch=2, lr=2e-5, betas=[.9,.99],
        weight_decay=0., clip=1., ema=.999, updates=25, device=str(d), trainable=s.names))

    @contextlib.contextmanager
    def averaged():
        saved = [p.detach().clone() for p in params]
        try:
            with torch.no_grad():
                for p,v in zip(params,ema): p.copy_(v)
            yield
        finally:
            with torch.no_grad():
                for p,v in zip(params,saved): p.copy_(v)

    def panel(step, kind):
        path = out/f'{step:05d}_{kind}.json.gz'
        with averaged() if kind == 'ema' else contextlib.nullcontext():
            with torch.random.fork_rng(devices=[d.index]):
                evaluate(m,s.ae,s.teacher,s.emb,s.mu,s.sd,semantic,d,path,out/f'{step:05d}_{kind}_vis')
        s.mode()
        return read(path)

    baseline = panel(0, 'raw')
    # Compare with archived initial panel using the existing metric implementation.
    archived = Path(__file__).resolve().parents[1]/'upstream_aligned_continuation/results/00000_raw.json.gz'
    historical = read(archived)
    write(out/'baseline_parity.json', dict(exact_rows=historical == baseline,
        all=compare(historical, baseline),moving=compare(historical, baseline, moving)))
    if historical != baseline:
        raise RuntimeError('Initial panel differs from pinned archive; inspect baseline_parity before training')
    for step in range(1,26):
        if offset >= len(schedule_batches):
            epoch += 1
            offset = 0
            schedule_batches = schedule(s.tr,epoch,16)
        z,l,txt,g,st,_ = s.prepare(schedule_batches[offset],13407+step)
        offset += 1
        opt.zero_grad(set_to_none=True)
        captured = []
        hook = m.DiffMLPs.net.register_forward_hook(lambda mod, inp, pred: captured.append(pred))
        try:
            _combined, terms = derived_nll(m,z,txt,l,g,st,
                decoder=lambda x:s.ae.decode_for_valid_lengths(x,l),
                mean=s.mu,std=s.sd,scales=s.teacher.scales())
        finally:
            hook.remove()
        total = terms['reconstruction']  # Physical term is diagnostic only.
        assert len(captured) == 1
        pred = terms['predicted_replicas'].transpose(-1,-2)[:,terms['mask']].reshape_as(captured[0])
        torch.testing.assert_close(pred,captured[0],rtol=0,atol=0)
        row = dict(step=step,total=float(total.detach()),
            **{k:float(terms[k].detach()) for k in
               ('reconstruction','native_mse','physical','height','pitch','velocity','penetration')})
        if step in (1,5,10,25):
            ga, = torch.autograd.grad(total,captured[0],retain_graph=True)
            assert torch.isfinite(ga).all()
            row['prediction_gradient'] = dict(diffusion=float(ga.norm()))
            if step == 1:
                direct = m.DiffMLPs.net.contact_embed.weight
                gd, = torch.autograd.grad(total,direct,retain_graph=True)
                assert torch.isfinite(gd).all() and gd.abs().sum() > 0
        assert all(np.isfinite(v) for k,v in row.items() if k != 'prediction_gradient')
        total.backward()
        row['gradient_norm'] = float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(ema,.999)
            torch._foreach_add_(ema,[p.detach() for p in params],alpha=.001)
        with (out/'train_log.jsonl').open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
        del total,_combined,terms,pred,captured
        if step in (1,5,10):
            for kind in ('raw','ema'):
                current = panel(step,kind)
                write(out/f'{step:05d}_{kind}_paired.json',
                      dict(all=compare(baseline,current),moving=compare(baseline,current,moving)))
    checkpoint = out/'step_00025.pt'
    atomic(dict(names=s.names,raw=[p.detach().cpu() for p in params],
                ema=[v.cpu() for v in ema],step=25,
                objective='derived_reconstruction_only'),checkpoint)
    comparisons = {}
    for kind in ('raw','ema'):
        current = panel(25,kind)
        previous_derived = read(Path('/disk1/jaehoon/derived_nll_25_20261222')/f'00025_{kind}.json.gz')
        previous_physics = read(archived.parent/f'00025_{kind}.json.gz')
        previous_control = read(archived.parent.parent/'reconstruction_control/results'/f'00025_{kind}.json.gz')
        comparisons[kind] = dict(all=compare(baseline,current),moving=compare(baseline,current,moving),
            versus_derived_physics=compare(previous_derived,current,moving),
            versus_old_physics=compare(previous_physics,current,moving),
            versus_native_control_all=compare(previous_control,current),
            versus_old_physics_all=compare(previous_physics,current),
            versus_derived_physics_all=compare(previous_derived,current),
            versus_native_control=compare(previous_control,current,moving))
    write(out/'outcome.json',dict(step=25,checkpoint_sha256=sha256(checkpoint),
        comparisons=comparisons,severe_movement_suppression=any(
            comparisons['raw']['moving'][k]['ratio'] < .7
            for k in ('root_speed_m_s','swing_speed_m_s'))))
    print('Completed exactly 25 reconstruction-only updates:',out,flush=True)


if __name__ == '__main__':
    main()
