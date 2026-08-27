import math
import nibabel as nib
import numpy as np
import os
import pyvista as pv
import torch
import wandb
from omegaconf import OmegaConf
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from typing import List, Dict, Tuple, Union

from environment_setup import load_config
from implicit_fn_attempt.im_dataset.dataset_factory import create_dataloaders
from implicit_fn_attempt.im_dataset.sampling_utils import grid_sampling, extract_surface
from implicit_fn_attempt.im_metrics.compute_recons_metric import ReconstructionMetricMediator
from implicit_fn_attempt.im_models import shape2vec, vessel_tok
from implicit_fn_attempt.im_training.train_utils import OccupancyCriterion, create_chunked_prediction_grid, occupancy_sampling_cuda, compute_accuracy, \
    set_reproducible_seed, get_checkpoint_dir, get_point_cloud_dir, determine_model_type_and_name

# Let us save the checkpoints on the mount directory.
cfg = load_config()
# Make TF32 fast paths available (good on A100s)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.backends.cudnn as cudnn

# -------------------------------
# Training & Validation Loop
# -------------------------------
def save_batched_point_cloud_as_vtp(cfg,
                                    pred: torch.Tensor,
                                    filenames: List[str],
                                    epoch: int,
                                    split: str,
                                    mediator: Union[ReconstructionMetricMediator, None],
                                    grid_pts: Union[torch.Tensor, None]) -> Tuple[
    np.ndarray, Dict[str, float]]:
    assert pred.shape[0] == len(filenames), "Batch size and filenames must match."
    # Get the save_dir based on the prediction target
    pc_dir = get_point_cloud_dir(cfg)
    save_dir = os.path.join(pc_dir, split, f"epoch_{epoch}")
    pred = pred.detach().cpu().numpy()
    os.makedirs(save_dir, exist_ok=True)
    for idx in range(pred.shape[0]):
        filename = filenames[idx]
        occupancy = (pred[idx] > 0).astype(np.uint8)
        save_scalar_field(occupancy, save_dir, filename)
        sampled_points, sampled_faces, skeleton_points = extract_surface(prediction_field=pred[idx],
                                                                         threshold=0
                                                                         )  # Since we predict the logits for occupancy.

        pv_mesh = pv.PolyData(sampled_points, sampled_faces)
        pv_mesh.save(os.path.join(save_dir, os.path.basename(filename)))
        # We also save the skeletonization output
        pv_skeleton = pv.PolyData(skeleton_points)
        pv_skeleton.save(os.path.join(save_dir, filename.replace(".vtp", "_skeleton.vtp")))

    # We shall return the last point cloud so that it can be logged to wandb
    # We just load the point cloud data regardless of whether it is occupancy or distance field
    sampled_points, _, _ = extract_surface(
        prediction_field=pred[idx],
        threshold=0)
    metric_dict = None
    if mediator is not None:
        # Let us also compute the metrics
        metric_dict = mediator.compute_metrics(prediction_dir=save_dir)
    return sampled_points, metric_dict


def setup_prediction_target(data_dict: Dict,
                            device: torch.cuda.device,
                            cfg) -> Tuple[torch.Tensor, torch.Tensor]:
    samples = data_dict["sampled_points"].to(device)
    if cfg.im_configs.training.use_eager:
        target = occupancy_sampling_cuda(padded_point_cloud=data_dict["point_cloud"].to(device),
                                         samples=samples,
                                         vertex_mask=data_dict["padding_mask"].to(device),
                                         midpoints=data_dict["midpoint"].to(device),
                                         P0=data_dict["P0"].to(device),
                                         P1=data_dict["P1"].to(device),
                                         segment_mask=data_dict["segment_padding_mask"].to(device),
                                         num_surface_samples=data_dict["num_surface_samples"].to(device),
                                         k=10, cfg=cfg)
    else:
        target = data_dict["occupancy_labels"].to(device, non_blocking=True)
    return samples, target


def train_model(model, num_epochs, device, train_dataloader, val_dataloader, cfg):
    """
    Train the encoder-decoder model on continuous distance field regression.

    Args:
        model (nn.Module): The EncoderDecoder model.
        num_epochs (int): Number of training epochs.
        device (torch.device): Computation device.
        train_dataloader (torch.utils.data.DataLoader): Dataloader of dicts with keys "sampled_points" and "distance_field".
        val_dataloader (torch.utils.data.DataLoader): Dataloader of dicts with keys "sampled_points" and "distance_field".
        cfg : The training configuration object.
    """
    # Setup the optimizer and loss function
    lr = cfg.im_configs.training.learning_rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)  # Already a lot of augmentation
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,  # number of epochs to go from lr_max -> lr_min
        eta_min=cfg.im_diff_configs.training.min_lr  # minimum lr at the end of the cycle
    )
    model.to(device)
    model.train()
    num_points_per_axis = cfg.im_configs.training.num_points_per_axis_sampling  # Same as sampling since we perform chunked prediction
    # We use occupancy loss for training.
    loss_name = "BCE"
    loss_fn = OccupancyCriterion(cfg=cfg)
    threshold = 0

    # -------------------------------
    # [ADDED] Resume support
    # -------------------------------
    start_epoch = 0
    best_cl_dice = 0.0
    resume_ckpt = getattr(cfg.im_configs.training, "resume_ckpt", None)  # e.g., 'last.pth' or 'model_epoch_40.pth'

    if resume_ckpt is not None:
        # map_location to ensure loading on CPU if CUDA is not available or to chosen device
        map_loc = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Load model + opt + scheduler, retrieve last epoch & best metric
        # model, opt, scheduler updated since call by reference.
        start_epoch, best_cl_dice = load_im_model_and_optimizer(
            cfg=cfg, model=model, name=resume_ckpt,
            optimizer=optimizer, scheduler=scheduler, map_location=map_loc
        )
        # Put model in train mode again
        model.train()
        print(
            f"[Resume] Loaded checkpoint '{resume_ckpt}' at epoch {start_epoch} with best_cl_dice={best_cl_dice:.6f}")
    else:
        print("[Resume] No checkpoint found to resume from. Starting from scratch.")

    # [MODIFIED] Progress bar now starts from start_epoch+1
    pbar = tqdm(range(start_epoch + 1, num_epochs + 1), dynamic_ncols=False)

    # We compute some metrics. However, on the validation set only.
    val_metric_mediator = ReconstructionMetricMediator(cfg=cfg, dataset=val_dataloader.dataset)
    # Logic to validate after every K epochs to save some time and compute
    save_every = int(cfg.im_configs.training.save_every)
    val_interval = max(1, save_every // 10)
    print(f"[Validation] scalar val every {val_interval} epochs; heavy eval every {save_every} epochs.")
    # Done for printing the existing values repeatedly till new validation values are computed.
    last_val_loss = avg_valid_acc = None
    for epoch in pbar:
        train_loss = train_acc = 0.0
        for train_data_dict in train_dataloader:
            train_filenames = train_data_dict["filename"]
            train_data_dict["sampled_points"], train_data_dict['target'] = setup_prediction_target(
                data_dict=train_data_dict,
                device=device,
                cfg=cfg,
            )

            pred_train = forward_pass(model=model,
                                      data_dict=train_data_dict,
                                      device=device,
                                      cfg=cfg)
            optimizer.zero_grad()
            # Since the distance field is positive,
            loss = loss_fn(pred_train, train_data_dict)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_acc += compute_accuracy(cfg=cfg, outputs=pred_train['x_hat'], labels=train_data_dict["target"],
                                          threshold=threshold)
        avg_train_loss = train_loss / len(train_dataloader)
        avg_train_acc = train_acc / len(train_dataloader)
        # -------------------------------
        # Validation Step: Generate occupancy and compute Chamfer Distance
        # -------------------------------
        did_validate = (epoch % val_interval == 0)  # <<< ADDED
        if did_validate:
            model.eval()
            with torch.no_grad():
                valid_loss = valid_acc = 0.0
                for val_data_dict in val_dataloader:
                    val_filenames = val_data_dict["filename"]
                    val_data_dict['sampled_points'], val_data_dict['target'] = setup_prediction_target(
                        data_dict=val_data_dict,
                        device=device,
                        cfg=cfg,
                    )
                    pred_val = forward_pass(model=model,
                                            data_dict=val_data_dict,
                                            device=device,
                                            cfg=cfg)
                    loss_val = loss_fn(pred_val, val_data_dict)
                    valid_loss += loss_val.item()
                    valid_acc += compute_accuracy(cfg=cfg,
                                                  outputs=pred_val['x_hat'],
                                                  labels=val_data_dict["target"],
                                                  threshold=threshold)
                avg_valid_loss = valid_loss / len(val_dataloader)
                avg_valid_acc = valid_acc / len(val_dataloader)
                last_val_loss, last_val_acc = avg_valid_loss, avg_valid_acc
        # We also save after every `save_every` epochs
        if epoch % cfg.im_configs.training.save_every == 0:
            save_im_model_and_optimizer(
                cfg=cfg,
                model=model,
                optimizer=optimizer,
                name=f"model_epoch_{epoch}.pth",
                epoch=epoch,
                best_cl_dice=best_cl_dice,
                scheduler=scheduler,
            )
            val_metric_dict = sample_intermediate_pc(cfg=cfg,
                                                     device=device,
                                                     epoch=epoch,
                                                     model=model,
                                                     num_points_per_axis=num_points_per_axis,
                                                     train_filenames=train_filenames,
                                                     data_dict_train=train_data_dict,
                                                     data_dict_val=val_data_dict,
                                                     val_filenames=val_filenames,
                                                     val_metric_mediator=val_metric_mediator)
            # We save the model with the best validation cl_dice
            if val_metric_dict['cl_dice'] > best_cl_dice:
                best_cl_dice = val_metric_dict['cl_dice']
                # Save the model checkpoint
                save_im_model_and_optimizer(cfg=cfg,
                                            model=model,
                                            optimizer=optimizer,
                                            name="best_model.pth",
                                            epoch=epoch,
                                            best_cl_dice=best_cl_dice,
                                            scheduler=scheduler)

        logger_dict = {
            f"Train_{loss_name}": avg_train_loss,
            "Train_Acc": avg_train_acc.item(),
            "lr": scheduler.get_last_lr()[0],
        }
        wandb_dict = {
            f"{loss_name}/Train": avg_train_loss,
        }
        # We keep printing the last computed validation loss and accuracy
        if last_val_loss is not None and last_val_acc is not None:
            logger_dict.update({
                f"Val_{loss_name}": last_val_loss,
                "Val_Acc": avg_valid_acc.item(),
            })
        if did_validate:
            wandb_dict.update({
                f"{loss_name}/Val": avg_valid_loss,
            })
        pbar.set_postfix(**logger_dict)
        # Let us log the results to wandb
        wandb.log(wandb_dict)
        model.train()
        # Adjust the learning rate
        scheduler.step()
    # Saving the last epoch as well.
    save_im_model_and_optimizer(
        cfg=cfg,
        model=model,
        optimizer=optimizer,
        name="last.pth",
        epoch=num_epochs,
        best_cl_dice=best_cl_dice,
        scheduler=scheduler,
    )


def forward_pass(model: nn.Module, data_dict: Dict[str, torch.Tensor], device: torch.device, cfg: OmegaConf):
    """
    Runs the forward pass of the model.
    :param model: nn.Module, The model to run the forward pass on.
    :param data_dict:
    :param device: torch.device, The device to run the model on.
    :return:
    """
    pred = model(data_dict=data_dict, device=device)
    return pred


@torch.inference_mode()
def sample_intermediate_pc(cfg, device, epoch, model, num_points_per_axis,
                           data_dict_train, data_dict_val,
                           train_filenames, val_filenames, val_metric_mediator) -> Dict[str, float]:
    """
    Sample a coarse point cloud for quick visualization.
    :param cfg: Configuration dataobject
    :param device: torch.device
    :param epoch: The epoch number.
    :param model: The prediction model.
    :param num_points_per_axis:
    :param data_dict_train: The training data dictionary containing the point cloud and padding mask.
    :param data_dict_val: The validation data dictionary containing the point cloud and padding mask.
    :param train_filenames:
    :param val_filenames:
    :return:
    """
    torch.cuda.empty_cache()  # Empty the cache before proceeding
    # Save some points for visualization
    grid_pts = grid_sampling(num_points_per_axis=num_points_per_axis)
    bs_val, bs_train = data_dict_val["point_cloud"].shape[0], data_dict_train["point_cloud"].shape[0]
    # We do not move grid points to GPU to avoid OOM
    # The CPU-GPU transfer slows things down a bit but, at high resolution, it is necessary.
    grid_pts = grid_pts.expand(bs_val, -1, -1)
    pred_val = batched_chunked_prediction(grid_pts=grid_pts,
                                          model=model,
                                          data_dict=data_dict_val,
                                          device=device,
                                          cfg=cfg)
    pred_val = pred_val.reshape(-1, num_points_per_axis, num_points_per_axis, num_points_per_axis)
    if cfg.im_configs.training.is_baseline:
        # NOTE: We could change the script `mc_sampling.py` instead.
        # It swaps the X and Z axes. Perhaps if you are generating the data from scratch,
        # it is not a bad idea to do the swap.
        # NOTE TO SELF: Do the swap in the `mc_sampling.py` script instead of here. Makes the downstream cleaner.
        pred_val = np.transpose(pred_val, (2, 1, 0))  # undo the X<->Z swap from mc_sampling.py
    pc_val, val_metric_dict = save_batched_point_cloud_as_vtp(cfg=cfg,
                                                              pred=pred_val,
                                                              filenames=val_filenames,
                                                              epoch=epoch,
                                                              split="val",
                                                              mediator=val_metric_mediator,
                                                              grid_pts=grid_pts)
    del pred_val, grid_pts
    # We need to clear the cache again
    torch.cuda.empty_cache()
    # The same with training epoch to check performance
    # Why do we do this?? Because, drop_last is False and not doing it would generate grid_pts of different batch dimensions
    grid_pts = grid_sampling(num_points_per_axis=num_points_per_axis)
    grid_pts = grid_pts.expand(bs_train, -1, -1).to(device)
    pred_train = batched_chunked_prediction(grid_pts=grid_pts,
                                            model=model,
                                            data_dict=data_dict_train,
                                            device=device,
                                            cfg=cfg)
    pred_train = pred_train.reshape(-1, num_points_per_axis, num_points_per_axis, num_points_per_axis)
    if cfg.im_configs.training.is_baseline:
        # NOTE: We could change the script `mc_sampling.py` instead.
        # It swaps the X and Z axes. Perhaps if you are generating the data from scratch,
        # it is not a bad idea to do the swap.
        # NOTE TO SELF: Do the swap in the `mc_sampling.py` script instead of here. Makes the downstream cleaner.
        pred_train = np.transpose(pred_train, (2, 1, 0))  # undo the X<->Z swap from mc_sampling.py
    pc_train, train_metric_dict = save_batched_point_cloud_as_vtp(cfg=cfg,
                                                  pred=pred_train,
                                                  filenames=train_filenames,
                                                  epoch=epoch,
                                                  split="train",
                                                  mediator=None,
                                                  grid_pts=grid_pts)
    # Let us also save the point clouds
    if pc_val is not None and pc_train is not None:
        wandb.log({
            "point_cloud/Train": wandb.Object3D(pc_train),
            "point_cloud/Val": wandb.Object3D(pc_val)
        })
    del pred_train, grid_pts
    torch.cuda.empty_cache()
    # We plot the metrics
    if val_metric_dict is not None:
        metrics = {}
        for k, v in val_metric_dict.items():
            metrics[f"val/{k}"] = v
        wandb.log(metrics)
        # Let us print the results to the terminal as well
        print(f"[Val Metrics] Epoch {epoch}: " + ", ".join([f"{k}: {v:.4f}" for k, v in val_metric_dict.items()]))

    if train_metric_dict is not None:
        metrics = {}
        for k, v in train_metric_dict.items():
            metrics[f"train/{k}"] = v
        wandb.log(metrics)
        # Let us print the results to the terminal as well
        print(f"[Train Metrics] Epoch {epoch}: " + ", ".join([f"{k}: {v:.4f}" for k, v in train_metric_dict.items()]))

    return val_metric_dict


def batched_chunked_prediction(grid_pts, model, data_dict, cfg, device) -> torch.Tensor:
    # We will chunk the grid points to avoid OOM issues
    bs, num_coords, _ = grid_pts.shape
    chunk_size = cfg.im_configs.training.chunk_size  # We pick a small chunk size to avoid OOM issues
    batch_size_coords = chunk_size ** 3
    point_cloud = data_dict["point_cloud"].to(device)  # (B, N, 3)
    padding_mask = data_dict["padding_mask"].to(device)  # (B, N)
    # We can not send the predictions to GPU due to OOM
    pred_flatten = torch.zeros((bs, num_coords), dtype=torch.float32)  # CPU tensor
    num_batch_coords = math.ceil(num_coords / batch_size_coords)

    encoder_dict = model.encode(point_cloud, mask=padding_mask, extra_data=data_dict)
    for j in range(num_batch_coords):
        first_id = j * batch_size_coords
        last_id = min((j + 1) * batch_size_coords, num_coords)
        coordinates_curr = grid_pts[:, first_id:last_id]  # Loading all the batches at once
        with torch.no_grad():
            # Move the coordinates to GPU for inference
            coordinates_curr = coordinates_curr.to(device, non_blocking=True)
            pred_inference = model.decode(encoder_dict['x'], coordinates_curr,
                                          encoder_dict['adaptive_latent_mask'])["field_out"].squeeze(-1)  # (B, M) or (B, M ,3)
            pred_flatten[:, first_id:last_id] = pred_inference.cpu()  # Move to CPU since pred_flatten is on CPU
    return pred_flatten


def create_im_model(cfg):
    model_name, _ = determine_model_type_and_name(cfg=cfg)
    if model_name == "shape2vec":
        print("using Shape2Vec Set")
        assert cfg.im_configs.model.model_type in shape2vec.__dict__, "Invalid model type for topology-aware sampling."
        model = shape2vec.__dict__[cfg.im_configs.model.model_type](cfg=cfg)
    else:
        # Safeguards already in determine_model_type_and_name
        print("using VesselTok")
        assert cfg.im_configs.model.model_type in vessel_tok.__dict__, "Invalid model type for topology-aware sampling."
        model = vessel_tok.__dict__[cfg.im_configs.model.model_type](cfg=cfg)
    return model


def save_im_model_and_optimizer(cfg, model, optimizer, name, epoch, best_cl_dice, scheduler):
    """
    Save the model and optimizer state to a file.

    :param cfg: The configuration data object.
    :param model: The model to save.
    :param optimizer: The optimizer to save.
    :param name: The name of the file to save to.
    :param epoch: The epoch number associated with this checkpoint.
    :param best_cl_dice: The best validation CL Dice value observed so far.
    :param scheduler: The scheduler if any.
    """
    save_dir = get_checkpoint_dir(cfg)
    os.makedirs(save_dir, exist_ok=True)
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'best_cl_dice': best_cl_dice,
    }
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    torch.save(checkpoint, os.path.join(save_dir, name))


def load_im_model_and_optimizer(cfg, model, name, optimizer=None, scheduler=None, map_location=None):
    """
    Load the model and optimizer state from a file.
    :param name: The name of the file to load from.
    :param optimizer: The optimizer to use
    :return: The model and optimizer.
    """
    checkpoint_dir = get_checkpoint_dir(cfg)
    print("Using checkpoint directory:", checkpoint_dir)
    checkpoint = torch.load(os.path.join(checkpoint_dir, name), map_location=map_location)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        # Return metadata with sensible defaults
    start_epoch = int(checkpoint.get('epoch', 0))
    best = float(checkpoint.get('best_cl_dice', 0.0))
    return start_epoch, best


def main():
    set_reproducible_seed(42)
    if cfg.im_configs.training.is_baseline:
        print("-----------------------------NOTE:-----------------------------"
              "\nThe baseline model data is generated with X-Z axis swap."
              "\nFor now, we swap the axes during inference."
              "\nIf you are creating the dataset again, change the mc_sampling.py script and comment the axes swap here.")
    def get_wandb_run_name():
        if cfg.im_configs.training.is_baseline:
            _, model_type = determine_model_type_and_name(cfg=cfg)
            return f"{model_type}_{cfg.im_configs.dataset.dataset_type}_baseline"
        # We treat the ablation of pseudo radius as a separate component
        if cfg.im_configs.training.ablate_pseudo_rad_effects:
            _, model_type = determine_model_type_and_name(cfg=cfg)
            return f"{model_type}_{cfg.im_configs.dataset.dataset_type}_radius_ablation_{cfg.im_configs.training.occupancy_radius}"
        _, model_type = determine_model_type_and_name(cfg=cfg)
        return f"{model_type}_{cfg.im_configs.dataset.dataset_type}"

    resume_ckpt = getattr(cfg.im_configs.training, "resume_ckpt", None)  # e.g., 'last.pth' or 'model_epoch_40.pth'
    wandb.init(
        name=get_wandb_run_name(),
        project=cfg.im_configs.wandb.wandb_project,
        mode=cfg.im_configs.wandb.wandb_mode,
        dir=cfg.im_configs.wandb.wandb_directory,
        resume="allow" if resume_ckpt is not None else None,
    )
    # Let us print the configuration.
    # Better to be more explicit
    print(OmegaConf.to_yaml(cfg))
    model = create_im_model(cfg)
    num_epochs = cfg.im_configs.training.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataloader, val_loader, _, _ = create_dataloaders(cfg=cfg)
    train_model(model, num_epochs, device, train_dataloader, val_loader, cfg=cfg)



# Let us create a point cloud result for each of the model checkpoints.
# Then, we can compare the results one by one

def save_scalar_field(udf, save_dir, filename):
    affine = np.eye(4)
    # 3) Wrap in a NIfTI image and save as compressed .nii.gz
    if isinstance(udf, torch.Tensor):
        udf = udf.cpu().numpy()
    img = nib.Nifti1Image(udf.astype(np.uint8), affine)
    nib.save(img, os.path.join(save_dir, filename.replace(".vtp", ".nii.gz")))


def save_vector_field(samples, vf, save_dir, filename):
    """
    Save the vector field as a vtp file.
    :param vf: The vector field to save.
    :param save_dir: The directory to save the file in.
    :param filename: The name of the file to save.
    """
    cloud = pv.PolyData(samples)
    vf = vf.reshape(-1, 3)
    cloud.point_data['vector'] = vf  # Reshape to (N, 3) if needed
    cloud.point_data['magnitude'] = np.linalg.norm(vf, axis=-1)
    cloud.save(os.path.join(save_dir, filename.replace(".vtp", "_vector_field.vtp")))



def run_chunked_prediction(chunk_size, device, model, num_points_per_axis, resolution_tuple,
                           save_dir, dataloader):
    os.makedirs(save_dir, exist_ok=True)
    with torch.cuda.amp.autocast(enabled=False):
        for data_dict in tqdm(dataloader, dynamic_ncols=False):
            # Since batch size is 1, we do not have to give any padding mask
            grid_pts, output, val_filenames, x_size, y_size, z_size = create_chunked_prediction_grid(
                cfg=cfg,
                num_points_per_axis=num_points_per_axis,
                chunk_size=chunk_size,
                device=device,
                model=model,
                data_dict=data_dict,
                save_dir=save_dir,
                resolution_tuple=resolution_tuple,
                smallest_axis=2)
            output = output.reshape(x_size, y_size, z_size).cpu().numpy()
            if cfg.im_configs.training.is_baseline:
                # NOTE: We could change the script `mc_sampling.py` instead.
                # It swaps the X and Z axes. Perhaps if you are generating the data from scratch,
                # it is not a bad idea to do the swap.
                # NOTE TO SELF: Do the swap in the `mc_sampling.py` script instead of here. Makes the downstream cleaner.
                output = np.transpose(output, (2, 1, 0))  # undo the X<->Z swap from mc_sampling.py
            # Let us save the grid for visualization
            filename = os.path.basename(val_filenames.pop())
            # We can also save the occupancy grid as a NIfTI file
            save_scalar_field((output > 0), save_dir, filename)
            sampled_points, sampled_faces, skeleton_points = extract_surface(prediction_field=output,
                                                                             threshold=0,
                                                                             resolution=resolution_tuple,
                                                                             )  # Since we predict the logits for occupancy.
            pv_mesh = pv.PolyData(sampled_points, faces=sampled_faces)
            pv_mesh.save(os.path.join(save_dir, filename))
            # We also save the skeletonization output
            pv_skeleton = pv.PolyData(skeleton_points)
            pv_skeleton.save(os.path.join(save_dir, filename.replace(".vtp", "_skeleton.vtp")))


@torch.inference_mode()
def inference():
    # Seed everything to ensure nearly reproducible results
    set_reproducible_seed(42)
    # Decide the prediction target
    model = create_im_model(cfg)
    # Let us compute the number of trainable parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters in the model: {num_params/1e6:.3f} million.")
    print("Using test split for inference.")
    train_loader, _, test_loader, all_loader = create_dataloaders(batch_size=1, cfg=cfg, is_eval=True)
    if cfg.im_configs.training.is_baseline:
        print("-----------------------------NOTE:-----------------------------"
              "\nThe baseline model data is generated with X-Z axis swap."
              "\nFor now, we swap the axes during inference."
              "\nIf you are creating the dataset again, change the mc_sampling.py script and comment the axes swap here.")
    if cfg.im_configs.dataset.test_dataset is not None:
        print(f"Switching from {cfg.im_configs.dataset.dataset_type} to {cfg.im_configs.dataset.test_dataset}")
        # print(f"Using the whole of {cfg.im_configs.dataset.test_dataset} for evaluation.")
        # test_loader = all_loader
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_im_model_and_optimizer(cfg=cfg,
                                model=model,
                                name="best_model.pth",
                                optimizer=None)
    model.to(device)
    model.eval()
    num_points_per_axis, chunk_size = cfg.im_configs.training.num_points_per_axis_sampling, cfg.im_configs.training.chunk_size  # 256, 64
    chunk_size = max(128, chunk_size)
    pc_dir = get_point_cloud_dir(cfg=cfg, is_eval=True)
    save_dir = os.path.join(pc_dir, "test_check", "epoch_inference")
    # The changes end here
    test_metric_mediator = ReconstructionMetricMediator(cfg=cfg, dataset=test_loader.dataset)

    run_chunked_prediction(
        chunk_size=chunk_size,
        device=device,
        model=model,
        num_points_per_axis=num_points_per_axis,
        resolution_tuple=None,  # (0.5, 0.5, 0.7),  # (0.78, 0.78, 0.5)
        save_dir=save_dir,
        dataloader=test_loader,
    )
    # We can also compute the metrics
    metric_dict = test_metric_mediator.compute_metrics(prediction_dir=save_dir)
    print("Test metrics:")
    for k, v in metric_dict.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    # main()
    # The inference functions need to be run separately. They are designed to be reproducible.
    # Running together will give the CUBLAS error.
    inference()
