"""Bounded checkpoint and production-path verification. No checkpoints are written."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.contact_conditioning import load_contact_conditioning_checkpoint
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.joint_objective import joint_posterior_terms, compose_joint_objective, joint_optimizer_parameter_groups
from train_physmard import load_generator, motion_feet
from utils.motion_representation import MotionRepresentation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    device = torch.device(a.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.manual_seed(17)
    torch.set_num_threads(2)
    root = Path(a.root)
    data = Path('/disk4/jaehoon/HumanML3D')
    base = '/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar'
    p0 = root / 'P0_final_5000/checkpoint_005000.pt'
    j3 = root / 'J3/checkpoint_001000.pt'
    ae_path = '/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'
    report = {'device': torch.cuda.get_device_name(device), 'checks': {}}
    def record(name, value=True):
        report['checks'][name] = value
        print(name, value, flush=True)
    def load_ae(path):
        ae = AE_models['AE_Model'](input_width=67)
        ae.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['ae'], strict=True)
        return ae.to(device).eval().requires_grad_(False)
    ae = load_ae(ae_path)
    model = physmard_manuscript(ae_dim=ae.output_emb_width, cond_mode='text',
        prediction='xstart', use_kl=False, contact_conditioning=True,
        contact_attention_mode='aligned_local').to(device)
    saved = load_generator(model, base, p0)
    record('P0_restored', True)
    conditioner = P3PosteriorConditioner(root / 'P3/posterior_update_64.pt',
        root / 'P3/p3_corrected_config.json', device)
    posterior = conditioner.posterior
    ck = torch.load(j3, map_location='cpu', weights_only=False)
    load_contact_conditioning_checkpoint(model, ck, 'ema')
    posterior.load_state_dict(ck['posterior'], strict=True)
    record('J3_restored', True)
    names = saved['metadata']['trainable_names']
    del ck, saved
    mean = torch.tensor(np.load(data / 'Mean.npy')[:67], device=device).float()
    std = torch.tensor(np.load(data / 'Std.npy')[:67], device=device).float()
    raw = torch.tensor(np.load(data / 'new_joint_vecs/001212.npy')[:64, :67], device=device).float()
    length = raw.shape[0] // 4 * 4
    motion = ((raw[:length] - mean) / std)[None]
    lengths = torch.tensor([length], device=device)
    captions = ['a person stands with their left arm raised']
    ric = MotionRepresentation()
    with torch.no_grad():
        latent = ric.encode(ae, motion, lengths, mean, std)
        text = model.encode_text(captions)
        ankle, toe = motion_feet(motion, lengths, mean, std)
        geom, states, *_ = joint_posterior_terms(posterior, ankle, toe, lengths, text)
        decoded = ric.decode(ae, latent, lengths // 4, mean, std)
        assert decoded.shape == motion.shape and torch.isfinite(decoded).all()
        record('native_AE_decode', list(decoded.shape))
    cawd_ae = load_ae('/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt')
    cawd = MotionRepresentation('cawd', 'research/cawd_ae/results/cawd_stats.npz')
    with torch.no_grad():
        cz = cawd.encode(cawd_ae, motion, lengths, mean, std)
        cd = cawd.decode(cawd_ae, cz, lengths // 4, mean, std)
        assert cd.shape == motion.shape and torch.isfinite(cd).all()
        record('CAWD_AE_decode', list(cd.shape))
    del cawd_ae, cz, cd
    model.eval()
    with torch.no_grad():
        generated = model.generate(captions, lengths // 4, 18, 1.0,
            geometry=geom, contact_states=states)
        result = ric.decode(ae, generated, lengths // 4, mean, std)
        assert result.shape == motion.shape and torch.isfinite(result).all()
        record('text_generation_oracle_motion_posterior_contacts', list(result.shape))
    groups = joint_optimizer_parameter_groups(model, posterior, 'J3', names)
    optimizer = torch.optim.AdamW(groups['optimizer'], betas=(0.9, 0.99), weight_decay=1e-5)
    model.train()
    optimizer.zero_grad()
    text = model.encode_text(captions)
    ankle, toe = motion_feet(motion, lengths, mean, std)
    geom, states, neglogz, kl_floor, _ = joint_posterior_terms(posterior, ankle, toe, lengths, text)
    total, metrics, A, B = model.forward_loss(latent, captions, lengths // 4,
        decoder=ric.decoder(ae, lengths // 4, mean, std), mean=mean, std=std,
        geometry=geom, contact_states=states, contact_calibration=posterior.scales(), return_terms=True)
    assert torch.isfinite(total)
    for name in ('height', 'pitch', 'velocity'):
        term = metrics['contact_' + name + '_nll_graph']
        params = [v for v in model.parameters() if v.requires_grad]
        grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        record('B_' + name + '_gradient_norm', float(torch.sqrt(sum(
            (g.float().square().sum() for g in grads if g is not None), term.new_zeros(()))).detach()))
    loss = compose_joint_objective('J3', A, B, neglogz, kl_floor)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all()
               for group in optimizer.param_groups for p in group['params'])
    optimizer.step()
    record('disposable_optimizer_step', {'A': float(A.detach()), 'B': float(B.detach())})
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
