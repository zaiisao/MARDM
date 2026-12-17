import os
from os.path import join as pjoin
import torch
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import numpy as np
import random
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.LengthEstimator import LengthEstimator
from utils.motion_process import recover_from_ric, plot_3d_motion, kit_kinematic_chain, t2m_kinematic_chain
import argparse
import json

def main(args):
    #################################################################################
    #                                      Seed                                     #
    #################################################################################
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # setting this to true significantly increase training and sampling speed
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    #################################################################################
    #                                       Data                                    #
    #################################################################################
    dim_pose = 64 if args.dataset_name == 'kit' else 67
    nb_joints = 21 if args.dataset_name == 'kit' else 22
    data_root = f'{args.dataset_dir}/KIT-ML/' if args.dataset_name == 'kit' else f'{args.dataset_dir}/HumanML3D/'
    mean = np.load(pjoin(data_root, 'Mean.npy'))
    std = np.load(pjoin(data_root, 'Std.npy'))
    #################################################################################
    #                                      Models                                   #
    #################################################################################
    model_dir = pjoin(args.checkpoints_dir, args.dataset_name, args.name, 'model')
    result_dir = pjoin('./generation', args.name)
    os.makedirs(result_dir, exist_ok=True)

    ae = AE_models[args.ae_model](input_width=dim_pose)
    ckpt = torch.load(pjoin(args.checkpoints_dir, args.dataset_name, args.ae_name, 'model',
                            'latest.tar' if args.dataset_name == 't2m' else 'net_best_fid.tar'), map_location='cpu')
    model_key = 'ae'
    ae.load_state_dict(ckpt[model_key])

    model_kwargs = {}
    if args.contact_conditioning:
        model_kwargs.update(contact_conditioning=True, contact_attention_mode='aligned_local', prediction='xstart')
    ema_mardm = MARDM_models[args.model](ae_dim=ae.output_emb_width, cond_mode='text', **model_kwargs)
    checkpoint_path = args.joint_checkpoint or pjoin(model_dir, 'latest.tar')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model_state = checkpoint.get('ema_mardm', checkpoint.get('ema_trainable', checkpoint.get('model_trainable')))
    if args.contact_conditioning and args.p0_checkpoint and args.base_checkpoint:
        from models.contact_conditioning import load_contact_conditioning_checkpoint
        # The joint checkpoint stores only trained deltas. Start from the P0
        # initialized full state, then overlay raw or EMA joint deltas.
        base = torch.load(args.base_checkpoint, map_location='cpu', weights_only=False)
        full = dict(base['ema_mardm'])
        p0 = torch.load(args.p0_checkpoint, map_location='cpu', weights_only=False)
        full.update(p0['ema_contact'])
        incompatible = ema_mardm.load_state_dict(full, strict=False)
        invalid = [k for k in incompatible.missing_keys
                   if not k.startswith(('clip_model.', 'contact_adapter.ordered_state_projection.'))]
        if invalid or incompatible.unexpected_keys:
            raise RuntimeError(f'incompatible base checkpoint: missing={invalid}, unexpected={incompatible.unexpected_keys}')
        load_contact_conditioning_checkpoint(ema_mardm, args.p0_checkpoint, 'ema')
        delta = checkpoint.get('ema_contact' if args.contact_variant == 'ema' else 'raw_contact',
                               checkpoint.get('ema_trainable' if args.contact_variant == 'ema' else 'model_trainable'))
        if delta is not None:
            missing, unexpected = ema_mardm.load_state_dict(delta, strict=False)
            if unexpected:
                raise RuntimeError(f'incompatible joint checkpoint: unexpected={unexpected}')
    elif model_state is not None:
        missing_keys2, unexpected_keys2 = ema_mardm.load_state_dict(model_state, strict=False)
        if unexpected_keys2 or any(not k.startswith('clip_model.') for k in missing_keys2):
            raise RuntimeError(f'incompatible MARDM checkpoint: missing={missing_keys2}, unexpected={unexpected_keys2}')
    else:
        raise ValueError('checkpoint does not contain a recognized MARDM state')

    length_estimator = LengthEstimator(512, 50)
    ckpt = torch.load(pjoin(args.checkpoints_dir, args.dataset_name, 'length_estimator', 'model', 'finest.tar'),
                      map_location='cpu')
    length_estimator.load_state_dict(ckpt['estimator'])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #################################################################################
    #                                     Sampling                                  #
    #################################################################################
    prompt_list = []
    length_list = []

    est_length = False
    if args.text_prompt != "":
        prompt_list.append(args.text_prompt)
        if args.motion_length == 0:
            est_length = True
        else:
            length_list.append(args.motion_length)
    elif args.text_path != "":
        with open(args.text_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                infos = line.split('#')
                prompt_list.append(infos[0])
                if len(infos) == 1 or (not infos[1].isdigit()):
                    est_length = True
                    length_list = []
                else:
                    length_list.append(int(infos[-1]))
    else:
        raise "A text prompt, or a file a text prompts are required!!!"

    ae.to(device)
    ema_mardm.to(device)
    length_estimator.to(device)

    ae.eval()
    ema_mardm.eval()
    length_estimator.eval()

    if est_length:
        print("Since no motion length are specified, we will use estimated motion lengthes!!")
        text_embedding = ema_mardm.encode_text(prompt_list)
        pred_dis = length_estimator(text_embedding)
        probs = F.softmax(pred_dis, dim=-1)
        token_lens = Categorical(probs).sample()
    else:
        token_lens = torch.LongTensor(length_list) // 4
        token_lens = token_lens.to(device).long()
    m_length = token_lens * 4
    captions = prompt_list

    sample = 0
    kinematic_chain = kit_kinematic_chain if args.dataset_name == 'kit' else t2m_kinematic_chain

    for r in range(args.repeat_times):
        print("-->Repeat %d" % r)
        with torch.no_grad():
            geometry = states = contact_sampler = None
            if args.contact_conditioning:
                ema_mardm.contact_conditioning = True
                if args.contact_plan:
                    plan = json.loads(open(args.contact_plan).read())
                    geometry = torch.tensor(plan['geometry'], device=device, dtype=torch.float32)
                    states = torch.tensor(plan['contact_states'], device=device, dtype=torch.long)
                elif args.p3_checkpoint and (args.deployment_prior or 'posterior' in checkpoint):
                    from models.foot_contact import load_posterior, load_deployment_prior, TextContactPlanSampler
                    posterior, _, _ = load_posterior(args.p3_checkpoint, device)
                    if 'posterior' in checkpoint:
                        posterior.load_state_dict(checkpoint['posterior'], strict=True)
                    if 'posterior' in checkpoint:
                        prior = posterior.contact_prior
                    else:
                        prior, _, _ = load_deployment_prior(args.deployment_prior, device)
                    contact_sampler = TextContactPlanSampler(posterior, prior)
                else:
                    raise ValueError('contact mode requires --contact-plan, or P3 plus a deployment prior (unless the joint checkpoint contains its posterior)')
            pred_latents = ema_mardm.generate(captions, token_lens, args.time_steps, args.cfg,
                                              temperature=args.temperature, hard_pseudo_reorder=args.hard_pseudo_reorder,
                                              geometry=geometry, contact_states=states, contact_sampler=contact_sampler)
            pred_motions = ae.decode_for_valid_lengths(pred_latents, token_lens)
            pred_motions = pred_motions.detach().cpu().numpy()
            data = pred_motions * std + mean

        for k, (caption, joint_data) in enumerate(zip(captions, data)):
            print("---->Sample %d: %s %d" % (k, caption, m_length[k]))
            s_path = pjoin(result_dir, str(k))
            os.makedirs(s_path, exist_ok=True)
            joint_data = joint_data[:m_length[k]]
            joint = recover_from_ric(torch.from_numpy(joint_data).float(), nb_joints).numpy()
            save_path = pjoin(s_path, "caption:%s_sample%d_repeat%d_len%d.mp4" % (caption, k, r, m_length[k]))
            plot_3d_motion(save_path, kinematic_chain, joint, title=caption, fps=20)
            np.save(pjoin(s_path, "caption:%s_sample%d_repeat%d_len%d.npy" % (caption, k, r, m_length[k])), joint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str, default='MARDM')
    parser.add_argument('--ae_name', type=str, default="AE")
    parser.add_argument('--ae_model', type=str, default='AE_Model')
    parser.add_argument('--model', type=str, default='MARDM-SiT-XL')
    parser.add_argument('--dataset_name', type=str, default='t2m')
    parser.add_argument('--dataset_dir', type=str, default='./datasets')

    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    parser.add_argument("--time_steps", default=18, type=int)
    parser.add_argument("--cfg", default=4.5, type=float)
    parser.add_argument("--temperature", default=1, type=float)

    parser.add_argument('--text_prompt', default='', type=str)
    parser.add_argument('--text_path', type=str, default="")
    parser.add_argument("--motion_length", default=0, type=int)
    parser.add_argument("--repeat_times", default=1, type=int)
    parser.add_argument('--hard_pseudo_reorder', action="store_true")
    parser.add_argument('--contact-conditioning', action='store_true')
    parser.add_argument('--contact-plan', type=str, default=None, help='JSON with geometry [B,12] and contact_states [B,2,4L]')
    parser.add_argument('--p3-checkpoint', type=str, default=None)
    parser.add_argument('--deployment-prior', type=str, default=None)
    parser.add_argument('--p0-checkpoint', type=str, default=None)
    parser.add_argument('--base-checkpoint', type=str, default=None)
    parser.add_argument('--contact-variant', choices=('raw','ema'), default='ema')
    parser.add_argument('--joint-checkpoint', type=str, default=None)
    arg = parser.parse_args()
    main(arg)
