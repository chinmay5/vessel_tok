# =========================================
# DDP-ENABLED TRAINING SCRIPT (defaults to GPUs 1 & 2)
# =========================================

"""
Multi-GPU (DDP) + Single-GPU training script for SiT/flow-matching over point clouds.
- Defaults to two GPUs (1 & 2 via CUDA_VISIBLE_DEVICES) but configurable.
- DDP-safe logging/checkpointing/sampling (rank-0 only)
- Clean tqdm over total epochs
- Handles optional branches via find_unused_parameters=True
"""
import glob
import logging
import math
import os
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from time import time
from typing import Tuple

import numpy as np
import pyvista as pv
import torch
import torch.distributed as dist               # [DDP CHANGE]
import torch.multiprocessing as mp             # [DDP CHANGE]
from torch.nn.parallel import DistributedDataParallel as DDP   # [DDP CHANGE]
from torch.utils.data import DataLoader        # [DDP CHANGE]
from torch.utils.data.distributed import DistributedSampler     # [DDP CHANGE]
from skimage import measure
from skimage.morphology import skeletonize
from tqdm import tqdm

from diffusion_on_implicit_fn.flow_matching_model.hunyuan_dit import Hunyuan3DDiT
from diffusion_on_implicit_fn.flow_matching_model.infill_atm_dataset import infill_atm_dataset_loader
from diffusion_on_implicit_fn.flow_matching_model.patch_creation import batch_drop_knn_neighborhood
from diffusion_on_implicit_fn.flow_matching_model.transport import create_transport, Sampler
from environment_setup import load_config
from implicit_fn_attempt.im_dataset.dataset_factory import create_dataloaders
from implicit_fn_attempt.im_dataset.sampling_utils import grid_sampling
from implicit_fn_attempt.im_metrics.compute_recons_metric import ReconstructionMetricMediator, compute_chamfer, \
    iou_computation
from implicit_fn_attempt.im_training.train_utils import get_checkpoint_dir, get_point_cloud_dir
from implicit_fn_attempt.im_training.train_val import create_im_model, load_im_model_and_optimizer, save_scalar_field

# Make TF32 fast paths available (good on A100s)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


#################################################################################
#                           Small utility helpers                               #
#################################################################################

def get_cfg_attr(cfg, dotted, default):
    """Safely read nested config attributes with a dotted path."""
    cur = cfg
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return default
        cur = getattr(cur, part)
    return cur


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """EMA update."""
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        if name in ema_params:
            ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


def create_logger(logging_dir, is_rank0: bool = True):
    """Simple logger to file + stdout (rank-0 only prints)."""
    os.makedirs(logging_dir, exist_ok=True)
    log_path = os.path.join(logging_dir, "log.txt")
    if is_rank0:
        logging.basicConfig(
            level=logging.INFO,
            format='[%(asctime)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(log_path)]
        )
    logger = logging.getLogger(__name__)
    return logger


# [DDP CHANGE] Init / cleanup / reduce helpers
def ddp_setup(rank, world_size):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def ddp_cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()

@torch.no_grad()
def reduce_mean(t: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= dist.get_world_size()
    return t


#################################################################################
#                          Stage-1 IM model utilities                           #
#################################################################################

def setup_stage_one_im_model(cfg, device) -> Tuple[torch.nn.Module, str, str]:
    ae = create_im_model(cfg)
    ae.eval()
    im_model_name = cfg.im_flow_matching.training.im_model_checkpoint_name
    print(f"Loading autoencoder {im_model_name}")
    print("Using occupancy")
    load_im_model_and_optimizer(cfg=cfg, model=ae, name=im_model_name, optimizer=None)

    for p in ae.parameters():
        p.requires_grad = False
    ae.to(device)

    # Derive relative paths for consistency
    im_encoder_ckpt_dir = get_checkpoint_dir(cfg)
    im_pc_dir = get_point_cloud_dir(cfg)
    im_pc_dir = get_config_specific_path(abs_path=im_pc_dir, base_path=cfg.im_configs.training.result_save_dir)
    im_encoder_ckpt_dir = get_config_specific_path(abs_path=im_encoder_ckpt_dir,
                                                   base_path=cfg.im_configs.training.ckpt_loc)
    return ae, im_encoder_ckpt_dir, im_pc_dir


def get_config_specific_path(abs_path, base_path):
    abs_path = Path(abs_path)
    base = Path(base_path)
    rel_path = abs_path.relative_to(base)
    return str(rel_path)


def get_flow_matching_checkpoint_dir(cfg, im_ckpt_dir):
    """
    Mirror the checkpoint folder layout used by the IM model, but under
    the flow-matching training root.
    """
    ckpt_root = cfg.im_flow_matching.training.ckpt_loc
    os.makedirs(ckpt_root, exist_ok=True)
    model_name = cfg.im_flow_matching.model.model_type
    # Keep a consistent nested structure
    save_dir = os.path.join(ckpt_root, model_name, im_ckpt_dir)
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def get_flow_matching_generated_point_cloud_dir(cfg, im_pc_dir):
    pc_save_dir = cfg.im_flow_matching.training.result_save_dir
    os.makedirs(pc_save_dir, exist_ok=True)
    model_name = cfg.im_flow_matching.model.model_type
    save_dir = os.path.join(pc_save_dir, model_name, im_pc_dir)
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


#################################################################################
#                                  Training                                     #
#################################################################################

cfg = load_config()


def build_scheduler(optimizer, total_epochs, warmup_epochs, lr_max, lr_min):
    # Make optimizer’s base lr == lr_max (LinearLR scales from 0 → 1 of base lr)
    for pg in optimizer.param_groups:
        pg["lr"] = lr_max

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_epochs
    )

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=lr_min
    )

    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


# ---------------------------
# [DDP CHANGE] Worker process
# ---------------------------
def _train_worker(rank: int, world_size: int):
    device = torch.device(f"cuda:{rank}")  # rank maps to local GPU index

    # DDP init
    if world_size > 1:
        ddp_setup(rank, world_size)

    # Seeding per-rank
    seed = 42 + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    # ----------------- Hyperparameters -----------------
    epochs = cfg.im_flow_matching.training.epochs
    log_every = get_cfg_attr(cfg, "im_flow_matching.training.log_every", 10)
    batch_size = cfg.im_flow_matching.training.batch_size
    save_every = cfg.im_flow_matching.training.save_every
    resume_ckpt = cfg.im_flow_matching.training.resume_ckpt_name
    cfg_scale = cfg.im_flow_matching.training.cfg_scale
    use_cfg = cfg.im_flow_matching.training.use_cfg

    is_rank0 = (rank == 0)

    # ----------------- Data -----------------
    # Training on ATM only (as in your original)
    if is_rank0:
        print("Changing to ATM dataset explicitly for training.")
    cfg.im_configs.dataset.dataset_type = "combined"
    # Original factory creates DataLoaders; we’ll re-wrap train with DistributedSampler
    base_loader, val_loader, _, _ = create_dataloaders(
        cfg=cfg,
        is_diffusion_dataset=True,
        batch_size=batch_size
    )

    # Filter to ATM
    base_loader.dataset.data = [x for x in base_loader.dataset.data if "ATM" in x]
    val_loader.dataset.data = [x for x in val_loader.dataset.data if "ATM" in x]
    if is_rank0:
        print("Training set size after filtering to ATM dataset:", len(base_loader.dataset.data))
        print("Validation set size after filtering to ATM dataset:", len(val_loader.dataset.data))

    # [DDP CHANGE] Rebuild train DataLoader with a DistributedSampler
    train_sampler = None
    if world_size > 1:
        train_sampler = DistributedSampler(
            base_loader.dataset, num_replicas=world_size, rank=rank, shuffle=True
        )

    train_loader = DataLoader(
        base_loader.dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=get_cfg_attr(cfg, "im_flow_matching.training.num_workers", 4),
        pin_memory=True,
        persistent_workers=get_cfg_attr(cfg, "im_flow_matching.training.persistent_workers", True),
        prefetch_factor=get_cfg_attr(cfg, "im_flow_matching.training.prefetch_factor", 2),
        collate_fn=base_loader.collate_fn if hasattr(base_loader, "collate_fn") else None,
    )

    # ----------------- Stage-1 model (frozen) -----------------
    if is_rank0:
        print("Loading checkpoint from the VAE trained on COMBINED dataset.")
    cfg.im_configs.dataset.dataset_type = "combined"
    vae, im_ckpt_dir, im_pc_dir = setup_stage_one_im_model(cfg=cfg, device=device)

    # ----------------- Experiment/CKPT dirs & logger -----------------
    if is_rank0:
        print("Setting up experiment folder...")
    experiment_dir = get_flow_matching_generated_point_cloud_dir(cfg=cfg, im_pc_dir=im_pc_dir)
    logger = create_logger(experiment_dir, is_rank0=is_rank0)
    if is_rank0:
        logger.info(f"Experiment directory created at {experiment_dir}")
    checkpoint_dir = get_flow_matching_checkpoint_dir(cfg=cfg, im_ckpt_dir=im_ckpt_dir)

    # ----------------- Model / EMA / Opt / Sched -----------------
    base_model = Hunyuan3DDiT().to(device)
    if is_rank0:
        logger.info(base_model.__class__.__name__)

    # [DDP CHANGE] Wrap with DDP
    if world_size > 1:
        model = DDP(
            base_model,
            device_ids=[rank],
            output_device=rank,
            find_unused_parameters=True,   # robust to optional branches
            broadcast_buffers=False
        )
    else:
        model = base_model

    ema = deepcopy(base_model).to(device)
    requires_grad(ema, False)
    opt = torch.optim.AdamW(base_model.parameters(), lr=1e-4, weight_decay=0.0)

    scheduler = build_scheduler(
        optimizer=opt,
        total_epochs=epochs,
        warmup_epochs=cfg.im_flow_matching.training.warmup_epochs,
        lr_max=cfg.im_flow_matching.training.lr,
        lr_min=cfg.im_flow_matching.training.lr_min,
    )

    # Resume (optional)
    start_epoch = 1
    if resume_ckpt is not None:
        fm_ckpt_dir = get_flow_matching_checkpoint_dir(cfg=cfg, im_ckpt_dir=im_ckpt_dir)
        ckpt_path = os.path.join(fm_ckpt_dir, resume_ckpt)
        if is_rank0:
            logger.info(f"Resuming from {ckpt_path}")
        state = torch.load(ckpt_path, map_location="cpu")
        base_model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        start_epoch = int(state["epoch"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if is_rank0:
            print(f"Resumed from epoch {start_epoch}")

    # Transport / Flow-matching
    transport = create_transport(path_type="Linear", prediction="velocity", loss_weight=None)
    transport_sampler = Sampler(transport)

    if is_rank0:
        logger.info(f"SiT Parameters: {sum(p.numel() for p in base_model.parameters()) / 1e6:,}M")

    # Prepare models
    update_ema(ema, base_model, decay=0)
    base_model.train()
    ema.eval()

    # Optional CFG sampling setup (just like original)
    n = batch_size
    ys = torch.randn(n, 512, 4, device=device)
    if use_cfg:
        y_null = torch.full((512, 4), 5.0, device=device)
        sample_model_kwargs = dict(cfg_scale=cfg_scale, y_null=y_null)
        model_fn = ema.forward_with_cfg
    else:
        sample_model_kwargs = dict(y=ys)
        model_fn = ema.forward

    # --------- Clean tqdm over TOTAL epochs (rank-0 only) ----------
    outer_total = epochs - start_epoch + 1
    pbar = tqdm(total=outer_total, initial=0, dynamic_ncols=True, disable=not is_rank0)
    pbar.set_description(f"Epochs {start_epoch}/{epochs}")

    if is_rank0:
        logger.info(f"Training for {epochs} epochs...")

    for epoch in range(start_epoch, epochs + 1):
        # [DDP CHANGE] Ensure different shuffles each epoch
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_loss = 0.0
        num_batches = 0

        for data_dict in train_loader:
            point_cloud_train = data_dict["point_cloud"].to(device, non_blocking=True)
            padding_mask_train = data_dict["padding_mask"].to(device, non_blocking=True)

            # Make a partial PC for conditional completion
            padded_incomplete_pc, padding_incomplete_pc_mask, _ = batch_drop_knn_neighborhood(
                point_cloud=point_cloud_train,
                valid_mask=~padding_mask_train,
                return_masks=True,
                min_keep=2000,  # Approx 50% points are retained
            )

            with torch.no_grad():
                x = vae.encode(point_cloud_train, mask=padding_mask_train, extra_data=data_dict)['x']
                y = vae.encode(padded_incomplete_pc, mask=padding_incomplete_pc_mask, extra_data=data_dict)['x']

            model_kwargs = dict(y=y)
            # Use the DDP-wrapped module for forward if in DDP
            model_for_loss = model if isinstance(model, DDP) else base_model
            loss_dict = transport.training_losses(model_for_loss, x, model_kwargs)
            loss = loss_dict["loss"].mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # [DDP CHANGE] EMA from underlying module
            update_ema(ema, base_model if not isinstance(model, DDP) else model.module)

            # [DDP CHANGE] Reduce loss for nice, consistent logging
            loss_val = loss.detach()
            loss_val = reduce_mean(loss_val)
            epoch_loss += float(loss_val.item())
            num_batches += 1

        # Checkpoint + sampling (rank-0 only)
        if save_every > 0 and (epoch % save_every == 0) and is_rank0:
            checkpoint = {
                "model": base_model.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "epoch": epoch,
                "scheduler_state_dict": scheduler.state_dict(),
            }
            checkpoint_path = os.path.join(checkpoint_dir, f"{epoch:04d}.pt")
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")

            # eval/sampling on rank-0 only
            base_model.eval()
            try:
                sample_from_flow_matching_model(
                    transport_sampler=transport_sampler,
                    use_cfg=use_cfg,
                    model_fn=model_fn,
                    sample_kwargs=sample_model_kwargs,
                    vae=vae,
                    device=device,
                    save_dir=os.path.join(experiment_dir, str(epoch)),
                    num_grid_points_per_axis=256,
                    val_loader=val_loader
                )
            finally:
                base_model.train()

        # Scheduler step
        scheduler.step()

        # Keep ranks in lockstep
        if dist.is_initialized():
            dist.barrier()

        # Rank-0 progress UI
        if is_rank0:
            mean_epoch_loss = (epoch_loss / max(1, num_batches))
            current_lr = opt.param_groups[0]["lr"]
            pbar.set_postfix(train_loss=f"{mean_epoch_loss:.6f}", lr=f"{current_lr:.2e}")
            pbar.update(1)
            pbar.set_description(f"Epochs {epoch}/{epochs}")

    if is_rank0:
        pbar.close()
        logger.info("Done!")

    if dist.is_initialized():
        ddp_cleanup()


#################################################################
# The utility functions we need for sampling
#################################################################

@torch.inference_mode()
def sample_from_flow_matching_model(transport_sampler, model_fn, sample_kwargs, use_cfg, vae, device, save_dir,
                                    val_loader, num_grid_points_per_axis=256):
    os.makedirs(save_dir, exist_ok=True)
    grid_pts = grid_sampling(num_points_per_axis=num_grid_points_per_axis)
    grid_pts = grid_pts.view(-1, 3).unsqueeze(0).to(device)  # (R^3, 3)
    chunk_size = 64  # decoding chunk size

    sample_fn = transport_sampler.sample_ode()
    with torch.no_grad():
        if val_loader is not None:
            print("Doing conditional sampling based on partial point clouds from the validation set")
            for data_iter_step, data_dict in enumerate(val_loader):
                point_cloud_val = data_dict["point_cloud"].to(device, non_blocking=True)
                padding_mask_val = data_dict["padding_mask"].to(device, non_blocking=True)
                batch_size = point_cloud_val.shape[0]

                padded_incomplete_pc, padding_incomplete_pc_mask, _ = batch_drop_knn_neighborhood(
                    point_cloud=point_cloud_val,
                    valid_mask=~padding_mask_val,
                    min_keep=2000,
                    return_masks=True
                )
                y = vae.encode(padded_incomplete_pc, mask=padding_incomplete_pc_mask, extra_data=data_dict)['x']

                zs = torch.randn(batch_size, 512, 4, device=device)
                if use_cfg:
                    print("Using classifier-free guidance sampling")
                    sample_kwargs['y'] = torch.cat([y, sample_kwargs['y_null'].unsqueeze(0).repeat(batch_size, 1, 1)], dim=0)
                    zs = torch.cat([zs, zs], dim=0)
                    sampled_array = sample_fn(zs, model_fn, **sample_kwargs)[-1]
                    sampled_array, _ = sampled_array.chunk(2, dim=0)
                else:
                    sample_kwargs['y'] = y
                    sampled_array = sample_fn(zs, model_fn, **sample_kwargs)[-1]

                perform_flow_matching_cond_sampling(
                    vae=vae,
                    sampled_array=sampled_array,
                    chunk_size=chunk_size,
                    device=device,
                    grid_pts=grid_pts,
                    num_grid_points_per_axis=num_grid_points_per_axis,
                    save_dir=save_dir,
                    padded_incomplete_pc=padded_incomplete_pc,
                    padding_incomplete_pc_mask=padding_incomplete_pc_mask,
                    filename_list=data_dict["filename"]
                )
                print("Doing a single pass for partial point cloud conditioning")
                return  # one batch only


def perform_flow_matching_cond_sampling(vae, sampled_array, chunk_size, device, grid_pts, num_grid_points_per_axis,
                                        save_dir, padded_incomplete_pc, padding_incomplete_pc_mask, filename_list):
    for j in range(sampled_array.shape[0]):
        single_pc = padded_incomplete_pc[j].squeeze(0)  # [Nmax, 3]
        single_mask = padding_incomplete_pc_mask[j].squeeze(0)
        single_pc = single_pc[: (~single_mask).sum(), :]  # [M,3]
        cloud = pv.PolyData(single_pc.cpu().numpy())
        cloud.save(os.path.join(save_dir, os.path.basename(filename_list[j]).replace(".vtp", "-partial.vtp")))

        # Chunked decoding
        pred_flatten = torch.zeros(
            (num_grid_points_per_axis * num_grid_points_per_axis * num_grid_points_per_axis),
            dtype=torch.float32, device=device)
        batch_size_coords = chunk_size ** 3
        num_coords = num_grid_points_per_axis ** 3
        num_batch_coords = math.ceil(num_coords / batch_size_coords)

        sampled_latent = sampled_array[j:j + 1]
        for chunk_j in range(num_batch_coords):
            first_id = chunk_j * batch_size_coords
            last_id = min((chunk_j + 1) * batch_size_coords, num_coords)
            coordinates_curr = grid_pts[:, first_id:last_id].to(device)
            pred_inference = vae.decode(sampled_latent, coordinates_curr)["field_out"].squeeze(-1)
            pred_flatten[first_id:last_id] = pred_inference

        filename = os.path.basename(filename_list[j])
        save_marching_cubes_flow_matching_mesh(
            pred_flatten=pred_flatten,
            num_grid_points_per_axis=num_grid_points_per_axis,
            filename=filename,
            save_dir=save_dir
        )


def save_marching_cubes_flow_matching_mesh(pred_flatten, num_grid_points_per_axis, filename, save_dir):
    volume = pred_flatten.detach().view(num_grid_points_per_axis, num_grid_points_per_axis,
                                        num_grid_points_per_axis).cpu().numpy()
    gap = 2. / num_grid_points_per_axis
    if (volume < 0).max() != 1 or (volume < 0).min() != 0:
        print("Isosurface not found")
        return
    verts, faces, _, _ = measure.marching_cubes(volume, 0, spacing=(gap, gap, gap))
    occupancy = volume.reshape(num_grid_points_per_axis, num_grid_points_per_axis, num_grid_points_per_axis)
    save_scalar_field((occupancy > 0), save_dir, filename)

    verts += -1
    cell_array = np.hstack([
        np.full((faces.shape[0], 1), 3, dtype=np.int64),  # the “3” for triangles
        faces.astype(np.int64)
    ]).ravel()
    mesh = pv.PolyData(verts, cell_array)
    mesh.save(os.path.join(save_dir, filename))
    # Skeletonized version for Chamfer distance
    binary_prediction = volume > 0
    skel = skeletonize(binary_prediction)
    skeleton_coords = np.argwhere(skel)
    skeleton_coords = skeleton_coords * np.array([gap, gap, gap])[None, :] + np.array([-1, -1, -1])[None, :]
    pv_skeleton = pv.PolyData(skeleton_coords)
    pv_skeleton.save(os.path.join(save_dir, filename.replace(".vtp", "_skeleton.vtp")))

##############################################################################################
# Code for the evaluation of the infilling performance
##############################################################################################

def load_flow_matching_model_for_inference(cfg, im_ckpt_dir, device, resume_ckpt):
    model = Hunyuan3DDiT().to(device)
    print(f"Loading flow-matching model for inference from checkpoint {resume_ckpt}")
    ema = deepcopy(model).to(device)
    requires_grad(ema, False)

    fm_ckpt_dir = get_flow_matching_checkpoint_dir(cfg=cfg, im_ckpt_dir=im_ckpt_dir)
    ckpt_path = os.path.join(fm_ckpt_dir, resume_ckpt)
    print(f"Loading flow-matching model from {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model"])
    ema.load_state_dict(state["ema"])
    print(f"Loaded flow-matching model from epoch {state['epoch']}")
    ema.eval()
    return ema


def generate_infill_metrics(save_dir):
    ############################################################
    class ReconstructionMetricNPZMediator(ReconstructionMetricMediator):
        def __init__(self, cfg, dataset):
            # We shall not call the __init__ of the parent class as we do not want its initialized values.
            super(ReconstructionMetricNPZMediator, self).__init__(
                cfg=cfg,
                dataset=dataset,
            )

        def compute_metrics(self, prediction_dir, filter_string=None):
            chamfer_dist_arr, iou_arr, cl_dice_arr, betti_error_list, betti_match_list, unmatch_pred_list, unmatch_gt_list = [], [], [], [], [], [], []
            from implicit_fn_attempt.im_metrics.cl_dice import ClDiceMetric
            import nibabel as nib
            metric = ClDiceMetric()
            # Now, we start the computation process
            # Check if the distance field exists and if it contains all the required files
            prediction_files = glob.glob(os.path.join(prediction_dir, "*nii.gz"))
            # The process is computationally expensive, so we skip it in validation
            for abs_filename in tqdm(prediction_files):
                filename = os.path.basename(abs_filename)  # Get the filename to compare
                # Chamfer distance
                if not os.path.exists(os.path.join(prediction_dir, filename.replace("nii.gz", "_skeleton.vtp"))):
                    # We run our skeletonization routine here
                    binary_prediction = nib.load(os.path.join(prediction_dir, abs_filename)).get_fdata() > 0.5
                    l, h, w = binary_prediction.shape[0: 3]
                    dx, dy, dz = 1 / l, 1 / h, 1 / w
                    skel = skeletonize(binary_prediction)
                    skeleton_coords = np.argwhere(skel)
                    skeleton_coords = skeleton_coords * np.array([dx, dy, dz])[None, :] + np.array([-1, -1, -1])[None,
                                                                                          :]
                    skeleton_pv = pv.PolyData(skeleton_coords)
                    skeleton_pv.save(os.path.join(prediction_dir, filename.replace("nii.gz", "_skeleton.vtp")))

                # We can also check if the poitn cloud file does not exist. We can generte them on the fly.
                if not os.path.exists(os.path.join(self.distance_field_path(), filename.replace("nii.gz", "_pc.npy"))):
                    binary_prediction = nib.load(os.path.join(prediction_dir, abs_filename)).get_fdata() > 0.5
                    l, h, w = binary_prediction.shape[0: 3]
                    dx, dy, dz = 1 / l, 1 / h, 1 / w
                    skel = skeletonize(binary_prediction)
                    skeleton_coords = np.argwhere(skel)
                    skeleton_coords = skeleton_coords * np.array([dx, dy, dz])[None, :] + np.array([-1, -1, -1])[None,
                                                                                          :]
                    # Now, we save the point cloud as a numpy file
                    np.save(os.path.join(self.distance_field_path(), filename.replace(".nii.gz", "_pc.npy")),
                            skeleton_coords.astype(np.float32))
                # Now, we can compute the chamfer distance
                chamfer_dist = compute_chamfer(
                    np.load(os.path.join(self.distance_field_path(), filename.replace(".nii.gz", "_pc.npy"))),
                    os.path.join(prediction_dir, filename.replace("nii.gz", "_skeleton.vtp")))
                chamfer_dist_arr.append(chamfer_dist)

                # We load the "labels" that have been pre-computed
                labels = nib.load(os.path.join(self.df_path, filename)).get_fdata().astype(np.uint8)
                # iou computation
                predicted_field = nib.load(
                    os.path.join(prediction_dir, filename)).get_fdata().astype(np.uint8)
                # We check if it is occupancy or distance field
                iou = iou_computation(labels.astype(bool), predicted_field.astype(bool))

                iou_arr.append(iou)

                # cl-dice computation
                cl_dice = metric(
                    torch.from_numpy(labels).unsqueeze(0).unsqueeze(0),
                    # Add batch and channel dimensions
                    torch.from_numpy(predicted_field).unsqueeze(0).unsqueeze(0)
                )[0]

                if np.isnan(cl_dice):
                    cl_dice = 0.0

                cl_dice_arr.append(cl_dice)
                # Let us print the results
                print(f"\n{filename} => Chamfer Distance: {chamfer_dist:.6f}, IoU: {iou:.6f}, ClDice: {cl_dice:.6f}",
                      sep="")
            # Aggregate the results
            chamfer_dist_mean, iou_mean, cl_dice_mean = np.mean(chamfer_dist_arr), np.mean(iou_arr), np.mean(
                cl_dice_arr)
            # Let us also include the variance
            chamfer_dist_var, iou_var, cl_dice_var = np.var(chamfer_dist_arr), np.var(iou_arr), np.var(cl_dice_arr)
            result_dict = {
                "chamfer_dist": chamfer_dist_mean.item(),
                "iou": iou_mean.item(),
                "cl_dice": cl_dice_mean.item(),
                "chamfer_dist_var": chamfer_dist_var.item(),
                "iou_var": iou_var.item(),
                "cl_dice_var": cl_dice_var.item()
            }
            return result_dict
        ###########################################
    ########################################################################################
    print("Loading ATM test dataset for metric computation.")
    cfg.im_configs.dataset.dataset_type = "combined"
    _, _, test_loader, _ = create_dataloaders(batch_size=1, cfg=cfg, is_eval=True)
    test_loader.dataset.data = [x for x in test_loader.dataset.data if "ATM" in x]
    print("Test set size after filtering to ATM dataset:", len(test_loader.dataset.data))
    test_metric_mediator = ReconstructionMetricNPZMediator(cfg=cfg, dataset=test_loader.dataset)
    metric_dict = test_metric_mediator.compute_metrics(prediction_dir=save_dir)
    print("Test metrics:")
    for k, v in metric_dict.items():
        print(f"{k}: {v}")


@torch.inference_mode()
def inference_performance():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading VAE checkpoint from the COMBINED dataset.")
    cfg.im_configs.dataset.dataset_type = "combined"
    vae, im_ckpt_dir, im_pc_dir = setup_stage_one_im_model(cfg=cfg, device=device)
    experiment_dir = get_flow_matching_generated_point_cloud_dir(cfg=cfg, im_pc_dir=im_pc_dir)
    save_dir = os.path.join(experiment_dir, "atm_infill_inference")
    print(f"Saving inference results to: {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    num_grid_points_per_axis = cfg.im_configs.training.num_points_per_axis_sampling
    grid_pts = grid_sampling(num_points_per_axis=num_grid_points_per_axis)

    grid_pts = grid_pts.view(-1, 3).unsqueeze(0).to(device)
    chunk_size = max(cfg.im_configs.training.chunk_size, 128)

    test_loader = infill_atm_dataset_loader(cfg=cfg)
    ema_model = load_flow_matching_model_for_inference(cfg=cfg, im_ckpt_dir=im_ckpt_dir, device=device,
                                                      resume_ckpt="10000.pt")
    transport = create_transport(path_type="Linear", prediction="velocity", loss_weight=None)
    transport_sampler = Sampler(transport)
    sample_fn = transport_sampler.sample_ode()
    print(f"SiT Parameters: {sum(p.numel() for p in ema_model.parameters()) / 1e6:,}M")

    n = 1
    ys = torch.randn(n, 512, 4, device=device)
    cfg_scale = cfg.im_flow_matching.training.cfg_scale
    use_cfg = cfg.im_flow_matching.training.use_cfg
    if use_cfg:
        print("Using classifier-free guidance sampling")
        y_null = torch.full((512, 4), 5.0, device=device)
        sample_model_kwargs = dict(cfg_scale=cfg_scale, y_null=y_null)
        model_fn = ema_model.forward_with_cfg
    else:
        sample_model_kwargs = dict(y=ys)
        model_fn = ema_model.forward

    with torch.no_grad():
        for data_dict in test_loader:
            padded_partial_point_cloud = data_dict["padded_partial_point_cloud"].to(device, non_blocking=True)
            padding_mask = data_dict["padding_mask"].to(device, non_blocking=True)
            assert padding_mask.sum() == 0, "Test-time point clouds should not have padding."
            y = vae.encode(padded_partial_point_cloud, mask=padding_mask, extra_data=data_dict)['x']
            zs = torch.randn(1, 512, 4, device=device)
            if use_cfg:
                sample_model_kwargs['y'] = torch.cat([y, sample_model_kwargs['y_null'].unsqueeze(0)], dim=0)
                zs = torch.cat([zs, zs], dim=0)
                sampled_array = sample_fn(zs, model_fn, **sample_model_kwargs)[-1]
                sampled_array, _ = sampled_array.chunk(2, dim=0)
            else:
                sample_model_kwargs['y'] = y
                sampled_array = sample_fn(zs, model_fn, **sample_model_kwargs)[-1]
            perform_flow_matching_cond_sampling(
                vae=vae,
                sampled_array=sampled_array,
                chunk_size=chunk_size,
                device=device,
                grid_pts=grid_pts,
                num_grid_points_per_axis=num_grid_points_per_axis,
                save_dir=save_dir,
                padded_incomplete_pc=padded_partial_point_cloud,
                padding_incomplete_pc_mask=padding_mask,
                filename_list=data_dict["filename"]
            )

    generate_infill_metrics(save_dir=save_dir)


# ---------------------------
# [DDP CHANGE] Launcher
# ---------------------------
def _decide_world_size_from_cfg(cfg) -> int:
    wanted = get_cfg_attr(cfg, "im_flow_matching.training.num_gpus_to_use", 2)  # default: 2 GPUs
    available = torch.cuda.device_count()
    if available == 0:
        return 0
    if wanted is None or wanted == -1:
        return available
    if wanted <= 0:
        return 1
    return max(1, min(int(wanted), available))

def main():
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    world_size = _decide_world_size_from_cfg(cfg)
    print("Using world size (num GPUs):", world_size)

     # Single-GPU path

    if world_size <= 1:
        # Single GPU path maps to cuda:0 in the currently visible list
        torch.cuda.set_device(0)
        _train_worker(rank=0, world_size=1)
        return

    # Multi-GPU (spawn)
    mp.spawn(
        fn=_train_worker,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )


if __name__ == "__main__":
    main()
    # inference_performance()
    # generate_infill_metrics("/mnt/dog/chinmay/temp/inverse_prob/paul_samples")
