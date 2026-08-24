# Create dataloaders
import math
import os
from typing import Dict

import nibabel as nib
import numpy as np
import pyvista as pv
import torch
from omegaconf import OmegaConf
from scipy.ndimage import label
from skimage.morphology import skeletonize
from torch import nn
from tqdm import tqdm

from environment_setup import load_config
from implicit_fn_attempt.im_dataset.dataset_factory import create_dataloaders
from implicit_fn_attempt.im_dataset.sampling_utils import extract_surface
from implicit_fn_attempt.im_models import shape2vec, vessel_tok
from implicit_fn_attempt.im_training.train_utils import create_chunked_prediction_grid, set_reproducible_seed, \
    get_checkpoint_dir, get_point_cloud_dir, determine_model_type_and_name

# Let us save the checkpoints on the mount directory.
cfg = load_config()
# Make TF32 fast paths available (good on A100s)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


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


# Let us create a point cloud result for each of the model checkpoints.
# Then, we can compare the results one by one

def save_prediction_field(raw_logits, save_dir, filename):
    affine = np.eye(4)
    # 3) Wrap in a NIfTI image and save as compressed .nii.gz
    # Convert the logits into probabilities using sigmoid.
    probs = torch.sigmoid(raw_logits)
    probs = probs.cpu().numpy()
    # for threshold in [0.40, 0.45, 0.50, 0.55, 0.60]:
    for threshold in [0.50]:  # We can just save the 0.5 threshold output for now.
        # This is a very bad piece of code.
        # Should be fixed later.
        threshold_save_dir = os.path.join(save_dir, f"threshold_{threshold}")
        os.makedirs(threshold_save_dir, exist_ok=True)
        binary_mask = probs > threshold
        img = nib.Nifti1Image(binary_mask.astype(np.uint8), affine)
        nib.save(img, os.path.join(threshold_save_dir, filename.replace(".vtp", ".nii.gz")))
        # Also saving the skeletonized output
        l, h, w = binary_mask.shape[0: 3]
        dx, dy, dz = 1 / l, 1 / h, 1 / w
        skel = skeletonize(binary_mask)
        skeleton_coords = np.argwhere(skel)
        skeleton_coords = skeleton_coords * np.array([dx, dy, dz])[None, :] + np.array([-1, -1, -1])[None, :]
        pv_skeleton = pv.PolyData(skeleton_coords)
        pv_skeleton.save(os.path.join(threshold_save_dir, filename.replace(".vtp", "_skeleton.vtp")))
    # We also save the raw probabilities for future reference.
    img = nib.Nifti1Image(probs.astype(np.float32), affine)
    nib.save(img, os.path.join(save_dir, filename.replace(".vtp", "_probs.nii.gz")))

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
            output = output.reshape(x_size, y_size, z_size)
            # Let us save the grid for visualization
            filename = os.path.basename(val_filenames.pop())
            print(filename)
            # We can also save the occupancy grid as a NIfTI file
            save_prediction_field(output, save_dir, filename)
            sampled_points, sampled_faces, skeleton_points = extract_surface(prediction_field=output.cpu().numpy(),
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
    print(f"Number of trainable parameters in the model: {num_params / 1e6:.3f} million.")
    print("Using test split for inference.")
    train_loader, _, test_loader, all_loader = create_dataloaders(batch_size=1, cfg=cfg, is_eval=True)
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
    for num_points_per_axis in (640, 768):
        print(f"Running inference at resolution {num_points_per_axis}^3.")
        chunk_size = max(128, cfg.im_configs.training.chunk_size)
        pc_dir = get_point_cloud_dir(cfg=cfg, is_eval=True)
        save_dir = os.path.join(pc_dir, "test_check", "epoch_inference", "various_resolutions",
                                f"resolution_{num_points_per_axis}")
        run_chunked_prediction(
            chunk_size=chunk_size,
            device=device,
            model=model,
            num_points_per_axis=num_points_per_axis,
            resolution_tuple=None,  # (0.5, 0.5, 0.7),  # (0.78, 0.78, 0.5)
            save_dir=save_dir,
            dataloader=test_loader,
        )

if __name__ == "__main__":
    inference()
