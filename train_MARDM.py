import os
from os.path import join as pjoin
import torch
import numpy as np
import random
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.optim as optim
from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.evaluators import Evaluators
from utils.datasets import Text2MotionDataset, collate_fn
import time
import copy
from collections import OrderedDict, defaultdict
from utils.train_utils import update_lr_warm_up, def_value, save, print_current_loss, update_ema
from utils.eval_utils import evaluation_mardm
import argparse


def validate_mardm_initializer(missing, unexpected, checkpoint_state, contact_conditioning):
    contact_keys_present = any(
        key.startswith('contact_adapter.') or '.geometry_cross_attn.' in key
        or '.contact_cross_attn.' in key for key in checkpoint_state
    )
    allowed = ('clip_model.',)
    if contact_conditioning and not contact_keys_present:
        allowed += ('contact_adapter.', '.geometry_cross_attn.', '.contact_cross_attn.')
    elif contact_conditioning:
        allowed += ('contact_adapter.ordered_state_projection.',)
    invalid_missing = [key for key in missing if not key.startswith(allowed)]
    if invalid_missing or unexpected:
        raise RuntimeError(f'Invalid MARDM initializer: missing={invalid_missing}, '
                           f'unexpected={unexpected}')


def main(args):
    if args.contact_conditioning:
        if args.dataset_name != 't2m':
            raise ValueError('P0 contact conditioning requires the HumanML3D t2m dataset')
        if args.model != 'MARDM-DDPM-XL' or args.prediction != 'xstart':
            raise ValueError('P0 requires MARDM-DDPM-XL with direct xstart prediction')
        if args.contact_attention_mode != 'aligned_local':
            raise ValueError('P0 uses aligned_local contact attention')
        if args.p3_checkpoint is None:
            raise ValueError('--p3-checkpoint is required for contact-conditioned training')
    if args.p0_checkpoint and (not args.contact_conditioning or not args.init_checkpoint):
        raise ValueError('--p0-checkpoint requires contact conditioning and --init-checkpoint')
    if args.is_continue and args.init_checkpoint:
        raise ValueError('--init-checkpoint and --is_continue cannot be used together')
    #################################################################################
    #                                      Seed                                     #
    #################################################################################
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.autograd.set_detect_anomaly(True)
    # setting this to true significantly increase training and sampling speed
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    #################################################################################
    #                                    Train Data                                 #
    #################################################################################
    if args.dataset_name == "t2m":
        data_root = f'{args.dataset_dir}/HumanML3D/'
        dim_pose = 67
    else:
        data_root = f'{args.dataset_dir}/KIT-ML/'
        dim_pose = 64
    motion_dir = pjoin(data_root, 'new_joint_vecs')
    text_dir = pjoin(data_root, 'texts')
    mean = np.load(pjoin(data_root, 'Mean.npy'))
    std = np.load(pjoin(data_root, 'Std.npy'))
    train_split_file = pjoin(data_root, 'train.txt')
    val_split_file = pjoin(data_root, 'val.txt')

    train_dataset = Text2MotionDataset(mean, std, train_split_file, args.dataset_name, motion_dir, text_dir,
                                          args.unit_length, args.max_motion_length, 20, evaluation=False)
    val_dataset = Text2MotionDataset(mean, std, val_split_file, args.dataset_name, motion_dir, text_dir,
                                          args.unit_length, args.max_motion_length, 20, evaluation=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, drop_last=True, num_workers=args.num_workers,
                              shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, drop_last=True, num_workers=args.num_workers,
                            shuffle=True)

    #################################################################################
    #                                    Eval Data                                  #
    #################################################################################
    if args.need_evaluation:
        eval_mean = np.load(f'utils/eval_mean_std/{args.dataset_name}/eval_mean.npy')
        eval_std = np.load(f'utils/eval_mean_std/{args.dataset_name}/eval_std.npy')
        split_file = pjoin(data_root, 'val.txt')
        eval_dataset = Text2MotionDataset(eval_mean, eval_std, split_file, args.dataset_name, motion_dir, text_dir,
                                          4, 196, 20, evaluation=True)
        eval_loader = DataLoader(eval_dataset, batch_size=32, num_workers=args.num_workers, drop_last=True,
                                 collate_fn=collate_fn, shuffle=True)
    #################################################################################
    #                                      Models                                   #
    #################################################################################
    model_dir = pjoin(args.checkpoints_dir, args.dataset_name, args.name, 'model')
    os.makedirs(model_dir, exist_ok=True)

    ae = AE_models[args.ae_model](input_width=dim_pose)
    ckpt = torch.load(pjoin(args.checkpoints_dir, args.dataset_name, args.ae_name, 'model',
                            'latest.tar' if args.dataset_name == 't2m' else 'net_best_fid.tar'), map_location='cpu')
    model_key = 'ae'
    ae.load_state_dict(ckpt[model_key])

    mardm = MARDM_models[args.model](
        ae_dim=ae.output_emb_width, cond_mode='text',
        contact_conditioning=args.contact_conditioning,
        contact_attention_mode=args.contact_attention_mode,
        prediction=args.prediction,
    )
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        state = initial.get('ema_mardm', initial.get('mardm', initial.get('state_dict', initial)))
        incompatible = mardm.load_state_dict(state, strict=False)
        validate_mardm_initializer(incompatible.missing_keys, incompatible.unexpected_keys,
                                   state, args.contact_conditioning)
    if args.p0_checkpoint:
        from models.contact_conditioning import load_contact_conditioning_checkpoint
        load_contact_conditioning_checkpoint(mardm, args.p0_checkpoint, args.p0_variant)
    if args.contact_conditioning:
        for name, parameter in mardm.named_parameters():
            parameter.requires_grad_(
                name.startswith('MARTransformer.0.contact_cross_attn.')
                or name.startswith(('contact_adapter.state_embedding.',
                                    'contact_adapter.state_position_side.',
                                    'contact_adapter.state_projection.',
                                    'contact_adapter.ordered_state_projection.'))
                or name in {
                    'DiffMLPs.net.cond_embed.weight', 'DiffMLPs.net.cond_embed.bias',
                    'DiffMLPs.net.final_layer.adaLN_modulation.1.weight',
                    'DiffMLPs.net.final_layer.adaLN_modulation.1.bias',
                }
            )
    ema_mardm = copy.deepcopy(mardm)
    ema_mardm.eval()
    for param in ema_mardm.parameters():
        param.requires_grad_(False)

    all_params = 0
    pc_transformer = sum(param.numel() for param in
                         [p for name, p in mardm.named_parameters() if not name.startswith('clip_model.')])
    all_params += pc_transformer
    print('Total parameters of all models: {:.2f}M'.format(all_params / 1000_000))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.need_evaluation:
        eval_wrapper = Evaluators(args.dataset_name, device=device)
    #################################################################################
    #                                    Training Loop                              #
    #################################################################################
    logger = SummaryWriter(model_dir)
    ae.eval()
    ae.to(device)
    mardm.to(device)
    ema_mardm.to(device)
    if args.contact_conditioning:
        from models.foot_contact.p3_conditioner import P3PosteriorConditioner
        p3_conditioner = P3PosteriorConditioner(args.p3_checkpoint, args.p3_config, device)
    else:
        p3_conditioner = None

    if args.contact_conditioning:
        head_names = {
            'DiffMLPs.net.cond_embed.weight', 'DiffMLPs.net.cond_embed.bias',
            'DiffMLPs.net.final_layer.adaLN_modulation.1.weight',
            'DiffMLPs.net.final_layer.adaLN_modulation.1.bias',
        }
        contact_parameters = [p for name, p in mardm.named_parameters()
                              if p.requires_grad and name not in head_names]
        head_parameters = [p for name, p in mardm.named_parameters()
                           if p.requires_grad and name in head_names]
        optimizer = optim.AdamW([
            {'params': contact_parameters, 'lr': args.contact_lr, 'lr_scale': 1.0},
            {'params': head_parameters, 'lr': args.conditioning_head_lr,
             'lr_scale': args.conditioning_head_lr / args.contact_lr},
        ], betas=(0.9, 0.99), lr=args.contact_lr, weight_decay=1e-5)
    else:
        optimizer = optim.AdamW(mardm.parameters(), betas=(0.9, 0.99), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.lr_decay)

    epoch = 0
    it = 0
    if args.is_continue:
        model_dir = pjoin(model_dir, 'latest.tar')
        checkpoint = torch.load(model_dir, map_location=device)
        missing_keys, unexpected_keys = mardm.load_state_dict(checkpoint['mardm'], strict=False)
        missing_keys2, unexpected_keys2 = ema_mardm.load_state_dict(checkpoint['ema_mardm'], strict=False)
        validate_mardm_initializer(missing_keys, unexpected_keys,
                                   checkpoint['mardm'], args.contact_conditioning)
        validate_mardm_initializer(missing_keys2, unexpected_keys2,
                                   checkpoint['ema_mardm'], args.contact_conditioning)
        optimizer.load_state_dict(checkpoint['opt_mardm'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        epoch, it = checkpoint['ep'], checkpoint['total_it']
        print("Load model epoch:%d iterations:%d" % (epoch, it))

    start_time = time.time()
    total_iters = args.epoch * len(train_loader)
    print(f'Total Epochs: {args.epoch}, Total Iters: {total_iters}')
    print('Iters Per Epoch, Training: %04d, Validation: %03d' % (len(train_loader), len(val_loader)))

    logs = defaultdict(def_value, OrderedDict())

    best_fid, best_div, best_top1, best_top2, best_top3, best_matching, clip_score = 1000, 0, 0, 0, 0, 100, -1
    worst_loss = 100

    while epoch < args.epoch:
        ae.eval()
        mardm.train()

        for i, batch_data in enumerate(train_loader):
            it += 1
            if it < args.warm_up_iter:
                if args.contact_conditioning:
                    warmup = args.contact_lr * (it + 1) / (args.warm_up_iter + 1)
                    for group in optimizer.param_groups:
                        group['lr'] = warmup * group.get('lr_scale', 1.0)
                else:
                    update_lr_warm_up(it, args.warm_up_iter, optimizer, args.lr)

            conds, motion, m_lens = batch_data
            motion = motion.detach().float().to(device)
            m_lens = m_lens.detach().long().to(device)

            latent = ae.encode(motion)
            conds = conds.to(device).float() if torch.is_tensor(conds) else conds
            if p3_conditioner is not None:
                with torch.no_grad():
                    text_embedding = mardm.encode_text(conds)
                    geometry, contact_states = p3_conditioner.sample(
                        motion, m_lens, text_embedding, mean, std
                    )
            else:
                geometry = contact_states = None
            loss = mardm.forward_loss(latent, conds, m_lens // 4,
                                      geometry=geometry, contact_states=contact_states,
                                      conditioning_demanding_probability=(
                                          args.conditioning_demanding_probability
                                          if p3_conditioner is not None else 0.0
                                      ))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            logs['loss'] += loss.item()
            logs['lr'] += optimizer.param_groups[0]['lr']
            update_ema(mardm, ema_mardm,
                       args.contact_ema_decay if args.contact_conditioning else 0.9999)

            if it % args.log_every == 0:
                mean_loss = OrderedDict()
                for tag, value in logs.items():
                    logger.add_scalar('Train/%s' % tag, value / args.log_every, it)
                    mean_loss[tag] = value / args.log_every
                logs = defaultdict(def_value, OrderedDict())
                print_current_loss(start_time, it, total_iters, mean_loss, epoch=epoch, inner_iter=i)

        save(pjoin(model_dir, 'latest.tar'), epoch, mardm, optimizer, scheduler,
             it, 'mardm', ema_mardm=ema_mardm)
        epoch += 1
        #################################################################################
        #                                      Eval Loop                                #
        #################################################################################
        print('Validation time:')
        ae.eval()
        mardm.eval()
        val_loss = []
        with torch.no_grad():
            for i, batch_data in enumerate(val_loader):
                conds, motion, m_lens = batch_data
                motion = motion.detach().float().to(device)
                m_lens = m_lens.detach().long().to(device)

                latent = ae.encode(motion)
                conds = conds.to(device).float() if torch.is_tensor(conds) else conds
                if p3_conditioner is not None:
                    text_embedding = mardm.encode_text(conds)
                    geometry, contact_states = p3_conditioner.sample(
                        motion, m_lens, text_embedding, mean, std
                    )
                else:
                    geometry = contact_states = None
                loss = mardm.forward_loss(latent, conds, m_lens // 4,
                                          geometry=geometry, contact_states=contact_states,
                                          conditioning_demanding_probability=(
                                              args.conditioning_demanding_probability
                                              if p3_conditioner is not None else 0.0
                                          ))
                val_loss.append(loss.item())

        print(f"Validation loss:{np.mean(val_loss):.3f}")
        logger.add_scalar('Val/loss', np.mean(val_loss), epoch)
        if np.mean(val_loss) < worst_loss:
            print(f"Improved loss from {worst_loss:.02f} to {np.mean(val_loss)}!!!")
            worst_loss = np.mean(val_loss)
        if args.need_evaluation:
            best_fid, best_div, best_top1, best_top2, best_top3, best_matching, _, clip_score, writer, save_now= evaluation_mardm(
                model_dir, eval_loader, ema_mardm, ae, logger, epoch-1, best_fid=best_fid, clip_score_old=clip_score,
                best_div=best_div, best_top1=best_top1, best_top2=best_top2, best_top3=best_top3,
                best_matching=best_matching, eval_wrapper=eval_wrapper, device=device, train_mean=mean, train_std=std)
            if save_now:
                save(pjoin(model_dir, 'net_best_fid.tar'), epoch-1, mardm, optimizer, scheduler,
                     it, 'mardm', ema_mardm=ema_mardm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str, default='MARDM')
    parser.add_argument('--ae_name', type=str, default="AE")
    parser.add_argument('--ae_model', type=str, default='AE_Model')
    parser.add_argument('--model', type=str, default='MARDM-SiT-XL')
    parser.add_argument('--contact-conditioning', action='store_true')
    parser.add_argument('--contact-attention-mode', choices=('global', 'aligned_local'), default='global')
    parser.add_argument('--contact-lr', type=float, default=1e-4)
    parser.add_argument('--conditioning-head-lr', type=float, default=1e-5)
    parser.add_argument('--contact-ema-decay', type=float, default=0.99)
    parser.add_argument('--conditioning-demanding-probability', type=float, default=0.25)
    parser.add_argument('--prediction', choices=('epsilon', 'xstart'), default='epsilon')
    parser.add_argument('--p3-checkpoint', type=str, default=None)
    parser.add_argument('--p3-config', type=str, default='configs/physmard_p3_scheme2_adaptation.json')
    parser.add_argument('--init-checkpoint', type=str, default=None)
    parser.add_argument('--p0-checkpoint', type=str, default=None)
    parser.add_argument('--p0-variant', choices=('raw', 'ema'), default='ema')
    parser.add_argument('--dataset_name', type=str, default='t2m')
    parser.add_argument('--dataset_dir', type=str, default='./datasets')
    parser.add_argument("--max_motion_length", type=int, default=196)
    parser.add_argument("--unit_length", type=int, default=4)
    parser.add_argument('--batch_size', default=64, type=int)

    parser.add_argument('--epoch', default=500, type=int)
    parser.add_argument('--warm_up_iter', default=2000, type=int)
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument('--milestones', default=[50_000], nargs="+", type=int)
    parser.add_argument('--lr_decay', default=0.1, type=float)

    parser.add_argument('--diffmlps_batch_mul', type=int, default=4)
    parser.add_argument('--need_evaluation', action="store_true" )

    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument('--is_continue', action="store_true")
    parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints')

    parser.add_argument('--log_every', default=50, type=int)

    arg = parser.parse_args()
    main(arg)
