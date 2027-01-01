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
from utils.motion_process import recover_from_ric
import argparse


def mdm_geometric_losses(ae, predicted_latents, token_mask, motion, foot_contact, m_lens, mean, std,
                        include_position=True):
    """MDM-style xyz, finite-difference velocity and labeled foot-contact losses."""
    replicas, batch, latent_length, latent_dim = predicted_latents.shape
    frames = motion.shape[1]
    decoded = ae.decode(predicted_latents.reshape(replicas * batch, latent_length, latent_dim).permute(0, 2, 1))
    decoded = decoded.reshape(replicas, batch, frames, -1)
    mean = torch.as_tensor(mean, dtype=decoded.dtype, device=decoded.device).view(1, 1, 1, -1)
    std = torch.as_tensor(std, dtype=decoded.dtype, device=decoded.device).view(1, 1, 1, -1)
    predicted_motion = decoded * std + mean
    target_motion = motion.unsqueeze(0) * std + mean
    target_motion = target_motion.expand(replicas, -1, -1, -1)

    pred_xyz = recover_from_ric(predicted_motion.reshape(replicas * batch, frames, -1), 22)
    target_xyz = recover_from_ric(target_motion.reshape(replicas * batch, frames, -1), 22)
    pred_xyz = pred_xyz.reshape(replicas, batch, frames, 22, 3)
    target_xyz = target_xyz.reshape(replicas, batch, frames, 22, 3)

    device = decoded.device
    valid = torch.arange(frames, device=device).view(1, frames) < m_lens.view(-1, 1)
    predicted_frames = token_mask.repeat_interleave(4, dim=1)[:, :frames]
    position_mask = (valid & predicted_frames).view(1, batch, frames, 1, 1)
    if include_position:
        position_error = (pred_xyz - target_xyz).square()
        position_denominator = position_mask.sum().clamp_min(1) * 22 * 3 * replicas
        joint_position = (position_error * position_mask).sum() / position_denominator
    else:
        joint_position = decoded.new_zeros(())

    edge_valid = valid[:, 1:] & valid[:, :-1]
    edge_predicted = predicted_frames[:, 1:] | predicted_frames[:, :-1]
    velocity_mask = (edge_valid & edge_predicted).view(1, batch, frames - 1, 1, 1)
    pred_velocity = pred_xyz[:, :, 1:] - pred_xyz[:, :, :-1]
    target_velocity = target_xyz[:, :, 1:] - target_xyz[:, :, :-1]
    velocity_error = (pred_velocity - target_velocity).square()
    velocity_denominator = velocity_mask.sum().clamp_min(1) * 22 * 3 * replicas
    joint_velocity = (velocity_error * velocity_mask).sum() / velocity_denominator

    # HumanML3D's final four channels are left ankle/foot then right
    # ankle/foot contact labels; require contact at both ends of an edge.
    foot_joints = torch.tensor([7, 10, 8, 11], device=device)
    labels = foot_contact.to(device=device) > 0.5
    contact_edges = labels[:, 1:] & labels[:, :-1]
    contact_mask = contact_edges & (edge_valid & edge_predicted).unsqueeze(-1)
    pred_feet = pred_xyz.index_select(3, foot_joints)
    foot_displacement = pred_feet[:, :, 1:] - pred_feet[:, :, :-1]
    contact_mask = contact_mask.unsqueeze(0).unsqueeze(-1)
    contact_denominator = contact_mask.sum().clamp_min(1) * 3 * replicas
    foot_contact_loss = (foot_displacement.square() * contact_mask).sum() / contact_denominator

    return joint_position, joint_velocity, foot_contact_loss


def save_milestone_checkpoint(path, model, ema_model, update):
    """Keep inference-ready raw and EMA weights at requested global updates."""
    state = {}
    for name, source in (("mardm", model), ("ema_mardm", ema_model)):
        weights = {key: value.detach().cpu() for key, value in source.state_dict().items()
                   if not key.startswith("clip_model.")}
        state[name] = weights
    state["total_it"] = update
    temporary_path = path + ".tmp"
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def main(args):
    geometry_enabled = any(weight != 0.0 for weight in
                           (args.lambda_rcxyz, args.lambda_vel, args.lambda_fc))
    if geometry_enabled and args.dataset_name != 't2m':
        raise ValueError('MDM HumanML3D geometric losses require --dataset_name t2m.')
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
                                          args.unit_length, args.max_motion_length, 20, evaluation=False,
                                          return_foot_contact=geometry_enabled)
    val_dataset = Text2MotionDataset(mean, std, val_split_file, args.dataset_name, motion_dir, text_dir,
                                        args.unit_length, args.max_motion_length, 20, evaluation=False,
                                        return_foot_contact=geometry_enabled)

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
    for parameter in ae.parameters():
        parameter.requires_grad_(False)

    mardm = MARDM_models[args.model](ae_dim=ae.output_emb_width, cond_mode='text')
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

    optimizer = optim.AdamW(mardm.parameters(), betas=(0.9, 0.99), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.lr_decay)

    epoch = 0
    it = 0
    if args.is_continue:
        checkpoint = torch.load(pjoin(model_dir, 'latest.tar'), map_location=device)
        missing_keys, unexpected_keys = mardm.load_state_dict(checkpoint['mardm'], strict=False)
        missing_keys2, unexpected_keys2 = ema_mardm.load_state_dict(checkpoint['ema_mardm'], strict=False)
        assert len(unexpected_keys) == 0
        assert len(unexpected_keys2) == 0
        assert all([k.startswith('clip_model.') for k in missing_keys])
        assert all([k.startswith('clip_model.') for k in missing_keys2])
        optimizer.load_state_dict(checkpoint['opt_mardm'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        # Checkpoints are written after the full epoch, while `ep` is zero-based.
        epoch, it = checkpoint['ep'] + 1, checkpoint['total_it']
        print("Load model epoch:%d iterations:%d" % (epoch, it))

    start_time = time.time()
    total_iters = args.epoch * len(train_loader)
    print(f'Total Epochs: {args.epoch}, Total Iters: {total_iters}')
    print('Iters Per Epoch, Training: %04d, Validation: %03d' % (len(train_loader), len(val_loader)))

    logs = defaultdict(def_value, OrderedDict())

    best_fid, best_div, best_top1, best_top2, best_top3, best_matching, clip_score = 1000, 0, 0, 0, 0, 100, -1
    worst_loss = 100
    milestone_updates = {2000, 5000, 10000, 20000, 24000} | set(range(30000, total_iters + 1, 10000))

    while epoch < args.epoch:
        ae.eval()
        mardm.train()

        for i, batch_data in enumerate(train_loader):
            it += 1
            if it < args.warm_up_iter:
                update_lr_warm_up(it, args.warm_up_iter, optimizer, args.lr)

            if geometry_enabled:
                conds, motion, m_lens, foot_contact = batch_data
                foot_contact = foot_contact.to(device).float()
            else:
                conds, motion, m_lens = batch_data
            motion = motion.detach().float().to(device)
            m_lens = m_lens.detach().long().to(device)

            with torch.no_grad():
                latent = ae.encode(motion)
            frame_lens = m_lens
            latent_lens = m_lens // 4

            conds = conds.to(device).float() if torch.is_tensor(conds) else conds

            if geometry_enabled:
                native_loss, predicted_latents, token_mask = mardm.forward_loss(
                    latent, conds, latent_lens, return_details=True)
                position_loss, velocity_loss, contact_loss = mdm_geometric_losses(
                    ae, predicted_latents, token_mask, motion, foot_contact, frame_lens, mean, std,
                    include_position=args.lambda_rcxyz != 0.0)
                loss = (native_loss + args.lambda_rcxyz * position_loss +
                        args.lambda_vel * velocity_loss + args.lambda_fc * contact_loss)
                logs['loss_native'] += native_loss.item()
                logs['loss_joint_position'] += position_loss.item()
                logs['loss_joint_velocity'] += velocity_loss.item()
                logs['loss_foot_contact'] += contact_loss.item()
                logs['loss_weighted_joint_position'] += (args.lambda_rcxyz * position_loss).item()
                logs['loss_weighted_joint_velocity'] += (args.lambda_vel * velocity_loss).item()
                logs['loss_weighted_foot_contact'] += (args.lambda_fc * contact_loss).item()
            else:
                loss = mardm.forward_loss(latent, conds, latent_lens)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            logs['loss'] += loss.item()
            logs['lr'] += optimizer.param_groups[0]['lr']
            update_ema(mardm, ema_mardm, 0.9999)

            if it in milestone_updates:
                milestone_path = pjoin(model_dir, f'update_{it:06d}.tar')
                save_milestone_checkpoint(milestone_path, mardm, ema_mardm, it)
                print(f'Saved evaluation checkpoint: {milestone_path}')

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
                if geometry_enabled:
                    conds, motion, m_lens, foot_contact = batch_data
                    foot_contact = foot_contact.to(device).float()
                else:
                    conds, motion, m_lens = batch_data
                motion = motion.detach().float().to(device)
                m_lens = m_lens.detach().long().to(device)

                latent = ae.encode(motion)
                frame_lens = m_lens
                latent_lens = m_lens // 4

                conds = conds.to(device).float() if torch.is_tensor(conds) else conds

                if geometry_enabled:
                    native_loss, predicted_latents, token_mask = mardm.forward_loss(
                        latent, conds, latent_lens, return_details=True)
                    position_loss, velocity_loss, contact_loss = mdm_geometric_losses(
                        ae, predicted_latents, token_mask, motion, foot_contact, frame_lens, mean, std,
                        include_position=args.lambda_rcxyz != 0.0)
                    loss = (native_loss + args.lambda_rcxyz * position_loss +
                            args.lambda_vel * velocity_loss + args.lambda_fc * contact_loss)
                    logger.add_scalar('Val/loss_native', native_loss.item(), epoch)
                    logger.add_scalar('Val/loss_joint_position', position_loss.item(), epoch)
                    logger.add_scalar('Val/loss_joint_velocity', velocity_loss.item(), epoch)
                    logger.add_scalar('Val/loss_foot_contact', contact_loss.item(), epoch)
                else:
                    loss = mardm.forward_loss(latent, conds, latent_lens)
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
    parser.add_argument('--lambda_rcxyz', default=0.0, type=float)
    parser.add_argument('--lambda_vel', default=0.0, type=float)
    parser.add_argument('--lambda_fc', default=0.0, type=float)

    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument('--is_continue', action="store_true")
    parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints')

    parser.add_argument('--log_every', default=50, type=int)

    arg = parser.parse_args()
    main(arg)
