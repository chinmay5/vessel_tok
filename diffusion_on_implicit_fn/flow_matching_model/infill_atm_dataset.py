#######################################################################################
# Code to prepare a fixed version of the test samples. This way, we reduce stochasticity  of input
########################################################################################
import glob
import os

import torch

from diffusion_on_implicit_fn.flow_matching_model.patch_creation import batch_drop_knn_neighborhood
from environment_setup import load_config
from implicit_fn_attempt.im_dataset.dataset_factory import create_dataloaders
from implicit_fn_attempt.im_dataset.sampling_utils import load_unscaled_vtp
from implicit_fn_attempt.im_training.train_utils import set_reproducible_seed
import pyvista as pv

from skimage.morphology import ball, skeletonize
from scipy.ndimage import binary_dilation
import numpy as np
from typing import Tuple, Dict
import nibabel as nib

cfg = load_config()


def prepare_incomplete_pc_samples():
    set_reproducible_seed(42)
    # We should load only the ATM dataset here
    cfg.im_configs.dataset.dataset_type = "combined"
    _, _, test_loader, _ = create_dataloaders(
        cfg=cfg,
        is_diffusion_dataset=True,  # Since we do not need the query points
        batch_size=1
    )

    # We filter only ATM samples
    test_loader.dataset.data = [x for x in test_loader.dataset.data if "ATM" in x]
    print("Filtered ATM test dataset size:", len(test_loader.dataset.data))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # We run the process to generate partial point clouds for all test samples
    partial_pc_save_dir = cfg.setup.ATM_INFILL_DATASET_DIR
    if os.path.exists(partial_pc_save_dir):
        raise ValueError(f"Partial point cloud directory already exists: {partial_pc_save_dir}. "
                         f"Please remove it first to avoid overwriting existing data.")
    os.makedirs(partial_pc_save_dir)

    for idx, data_dict in enumerate(test_loader):
        point_cloud = data_dict["point_cloud"].to(device, non_blocking=True)
        filename = data_dict.get("filename", None)[0]  # Since we are working with batch size 1
        padding_mask = data_dict["padding_mask"].to(device, non_blocking=True)
        with torch.no_grad():
            # Generate partial point cloud
            # Make a partial PC for conditional completion
            padded_incomplete_pc, associated_mask, _ = batch_drop_knn_neighborhood(
                point_cloud=point_cloud,
                valid_mask=~padding_mask,
                return_masks=True,
                min_keep=2000,  # Approx 50% points are retained
            )
            # We can save the resulting point cloud as a vtp file.
            padded_incomplete_pc = padded_incomplete_pc.squeeze(0)  # [Nmax, C]
            kept_pts = padded_incomplete_pc[: (~associated_mask).sum(), :]  # [M,C]
            kept_pts = kept_pts.squeeze(0)
            cloud = pv.PolyData(kept_pts.cpu().numpy())
            save_filename = filename.replace(".vtp", "_partial.vtp")
            save_path = os.path.join(partial_pc_save_dir, save_filename)
            cloud.save(save_path)
            print(f"Saved partial point cloud to: {save_path}")


class InfillATMDataSet(torch.utils.data.Dataset):
    def __init__(self, partial_pc_dir):
        self.partial_pc_dir = partial_pc_dir
        # Some sanity checks
        if not os.path.exists(partial_pc_dir):
            raise ValueError(f"Provided partial point cloud directory does not exist: {partial_pc_dir}")
        self.file_list = [f for f in os.listdir(partial_pc_dir) if f.endswith("_partial.vtp")]


    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        file_path = os.path.join(self.partial_pc_dir, filename)
        cloud = load_unscaled_vtp(filename=file_path)
        points = torch.as_tensor(cloud.points, dtype=torch.float32)
        # We change the filename here since we want compatibility with original reconstruction metrics
        filename = filename.replace("_partial.vtp", ".vtp")
        return {
            "partial_point_cloud": points,
            "filename": filename
        }

def infill_atm_dataset_loader(cfg):
    # We have to create a custom collate function to provide padding mask attribute
    def dummy_collate_fn(batch):
        # A dummy collate function is created since we need the "padding_mask" attribute
        B = len(batch)
        assert B == 1, "Batch size greater than 1 not supported in this dummy collate fn."

        # ---- Gather variable-length fields (lists of tensors) ----
        data = batch[0]
        padded_partial_point_cloud  = data["partial_point_cloud"]

        padding_mask = torch.zeros(padded_partial_point_cloud.shape[0], dtype=torch.bool)
        filename = data["filename"]
        return {
            'padded_partial_point_cloud': padded_partial_point_cloud.unsqueeze(0),  # [B, maxN, 3]
            'padding_mask': padding_mask.unsqueeze(0),  # [B, maxN], True where PAD
            'filename': [filename],
        }

    dataset = InfillATMDataSet(partial_pc_dir=cfg.setup.ATM_INFILL_DATASET_DIR)
    print("Loading samples from the ATM Infill dataset...")
    print("Infill ATM dataset size:", len(dataset))
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=dummy_collate_fn,
    )
    return data_loader

# --------------------------------------------------------------------------
# A utility function to render points as voxel grid, skeletonize, and save as VTI/VTP
# --------------------------------------------------------------------------
# -----------------------------
# Bounds
# -----------------------------
def compute_bounds(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pmin = points.min(axis=0)
    pmax = points.max(axis=0)
    extent = pmax - pmin
    eps = 1e-6
    extent = np.maximum(extent, eps)
    pmax = pmin + extent
    return pmin, pmax


# -----------------------------
# Isotropic voxelization helpers
# -----------------------------
def isotropic_mapping_params(pmin: np.ndarray,
                             pmax: np.ndarray,
                             grid_size: int,
                             pad_vox: int) -> Dict:
    """
    Compute isotropic scale and per-axis voxel offsets so the bbox is centered
    inside a cubic grid. Remaining space is void.
    """
    extent = pmax - pmin
    usable = grid_size - 2 * pad_vox        # interior we may occupy
    if usable <= 1:
        raise ValueError("Padding too large for grid_size.")
    max_extent = float(np.max(extent))
    # world length per voxel (isotropic)
    s_vox = max_extent / (usable - 1)

    # number of voxels spanned by each axis if sampled with s_vox
    vox_span = extent / s_vox               # float
    # center the bbox within usable voxels: compute leading offset per axis
    # We want: idx_min = pad + offset_vox, idx_max = idx_min + (vox_span-1)
    offset_vox = 0.5 * ((usable - 1) - vox_span)

    return dict(s_vox=s_vox, offset_vox=offset_vox, usable=usable)


def world_to_grid_isotropic(points: np.ndarray,
                            pmin: np.ndarray,
                            params: Dict,
                            grid_size: int,
                            pad_vox: int) -> np.ndarray:
    """
    Map world coords -> (x,y,z) integer indices under isotropic scaling.
    idx = round( (world - pmin)/s_vox + pad + offset_vox )
    """
    s_vox = params["s_vox"]
    offset_vox = params["offset_vox"]  # shape (3,)
    idx_f = (points - pmin) / s_vox + (pad_vox + offset_vox)
    idx = np.round(idx_f).astype(np.int32)
    return np.clip(idx, 0, grid_size - 1)


def grid_to_world_isotropic(indices_xyz: np.ndarray,
                            pmin: np.ndarray,
                            params: Dict,
                            pad_vox: int) -> np.ndarray:
    """
    Inverse of world_to_grid_isotropic.
    world = (idx - pad - offset_vox)*s_vox + pmin
    """
    s_vox = params["s_vox"]
    offset_vox = params["offset_vox"]
    return (indices_xyz.astype(np.float32) - (pad_vox + offset_vox)) * s_vox + pmin


# -----------------------------
# Core ops
# -----------------------------
def voxelize_points(points: np.ndarray,
                    grid_size: int = 512,
                    thickness_voxels: int = 8) -> Tuple[np.ndarray, Dict]:
    """
    Voxelize points into a boolean grid of shape (Z,Y,X)=grid_size^3, using
    isotropic scaling based on the **largest** bbox extent. Remaining space is void.
    'thickness_voxels' is treated as DIAMETER => radius = thickness/2 (rounded).
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points; got {points.shape}")

    radius_vox = max(int(round(thickness_voxels / 2)), 1)
    pad_vox = radius_vox + 1

    pmin, pmax = compute_bounds(points)
    map_params = isotropic_mapping_params(pmin, pmax, grid_size, pad_vox)

    # (N,3) integer indices in (x,y,z)
    idx_xyz = world_to_grid_isotropic(points, pmin, map_params, grid_size, pad_vox)

    # Populate cubic boolean grid (z,y,x indexing)
    grid = np.zeros((grid_size, grid_size, grid_size), dtype=bool)
    grid[idx_xyz[:, 2], idx_xyz[:, 1], idx_xyz[:, 0]] = True

    # Thicken by spherical dilation (diameter≈thickness_voxels)
    selem = ball(radius_vox)
    grid_thick = binary_dilation(grid, selem)

    meta = dict(
        pmin=pmin,
        pmax=pmax,
        grid_size=grid_size,
        pad_vox=pad_vox,
        map_params=map_params,  # contains s_vox, offset_vox, usable
    )
    return grid_thick, meta


def compute_skeleton(grid_bool: np.ndarray) -> np.ndarray:
    return skeletonize(grid_bool.astype(np.uint8)).astype(bool)


# -----------------------------
# PyVista I/O
# -----------------------------
def read_points_with_pyvista(infile: str) -> np.ndarray:
    ds = pv.read(infile)
    if not isinstance(ds, pv.PolyData):
        ds = ds.extract_surface().cast_to_polydata()
    pts = np.asarray(ds.points, dtype=np.float32)
    if pts.size == 0:
        raise ValueError(f"No points found in {infile}")
    return pts


def save_points_as_vtp_with_vertices(points_xyz: np.ndarray, out_path: str):
    n = points_xyz.shape[0]
    poly = pv.PolyData()
    poly.points = points_xyz
    verts = np.hstack([np.ones((n, 1), dtype=np.int64),
                       np.arange(n, dtype=np.int64).reshape(-1, 1)]).ravel()
    poly.verts = verts
    poly.save(out_path, binary=True)


# -----------------------------
# NIfTI helpers (affine consistent with isotropic mapping)
# -----------------------------
def nifti_affine_from_meta(meta: Dict) -> np.ndarray:
    """
    Build affine mapping (X,Y,Z) voxel indices -> world coords with isotropic scale.
    world = (idx - pad - offset_vox) * s_vox + pmin
    """
    pmin = meta["pmin"]
    pad_vox = meta["pad_vox"]
    s_vox = meta["map_params"]["s_vox"]
    offset_vox = meta["map_params"]["offset_vox"]

    aff = np.eye(4, dtype=np.float64)
    aff[0, 0] = s_vox
    aff[1, 1] = s_vox
    aff[2, 2] = s_vox
    # Translation per axis: pmin - s_vox*(pad + offset_vox)
    aff[0, 3] = pmin[0] - s_vox * (pad_vox + offset_vox[0])
    aff[1, 3] = pmin[1] - s_vox * (pad_vox + offset_vox[1])
    aff[2, 3] = pmin[2] - s_vox * (pad_vox + offset_vox[2])
    return aff


def save_bool_volume_as_nii(grid_zyx_bool: np.ndarray, meta: Dict, out_path: str):
    """
    Save boolean (Z,Y,X) array as NIfTI (X,Y,Z) with affine consistent with isotropic mapping.
    """
    data_xyz = np.transpose(grid_zyx_bool.astype(np.uint8), (2, 1, 0))  # -> (X,Y,Z)
    affine = nifti_affine_from_meta(meta)
    img = nib.Nifti1Image(data_xyz, affine)
    nib.save(img, out_path)


# -----------------------------
# Top-level API
# -----------------------------
def process_point_cloud_to_voxels_and_nii_vtp(
    infile: str,
    outdir: str,
    grid_size: int = 512,
    thickness_voxels: int = 8,
    save_npys: bool = False,
    nii_vox_name: str = "voxel_grid.nii.gz",
    nii_skel_name: str = "skeleton.nii.gz",
    vtp_skel_name: str = "skeleton.vtp",
):
    """
    PyVista -> cubic 512^3 (default) isotropic voxel grid (void elsewhere) -> skeleton -> NIfTI + VTP.
    """
    os.makedirs(outdir, exist_ok=True)

    print(f"[INFO] Reading points from: {infile}")
    pts_world = read_points_with_pyvista(infile)

    print(f"[INFO] Voxelizing to {grid_size}^3 (isotropic) with thickness={thickness_voxels} (≈ radius {thickness_voxels/2:.1f})")
    grid, meta = voxelize_points(pts_world, grid_size=grid_size, thickness_voxels=thickness_voxels)

    print("[INFO] Skeletonizing 3D volume...")
    skel = compute_skeleton(grid)

    if save_npys:
        np.save(os.path.join(outdir, "voxel_grid.npy"), grid)
        np.save(os.path.join(outdir, "skeleton.npy"), skel)
        print("[OK] Saved voxel_grid.npy and skeleton.npy")

    # NIfTI outputs (with affine consistent w/ isotropic mapping)
    nii_vox_path = os.path.join(outdir, nii_vox_name)
    nii_skel_path = os.path.join(outdir, nii_skel_name)
    save_bool_volume_as_nii(grid, meta, nii_vox_path)
    save_bool_volume_as_nii(skel, meta, nii_skel_path)
    print(f"[OK] Saved NIfTI volumes:\n  - {nii_vox_path}\n  - {nii_skel_path}")

    # Skeleton point cloud back to world coords (for quick inspection)
    skel_indices_zyx = np.argwhere(skel)  # (M,3) z,y,x
    if skel_indices_zyx.size == 0:
        print("[WARN] Skeletonization produced no voxels; writing empty VTP")
        world_pts = np.zeros((0, 3), dtype=np.float32)
    else:
        ijk_xyz = skel_indices_zyx[:, ::-1]  # x,y,z
        world_pts = grid_to_world_isotropic(
            ijk_xyz, meta["pmin"], meta["map_params"], meta["pad_vox"]
        ).astype(np.float32)

    vtp_path = os.path.join(outdir, vtp_skel_name)
    save_points_as_vtp_with_vertices(world_pts, vtp_path)
    print(f"[OK] Saved skeleton VTP: {vtp_path}")
    print("[DONE]")



if __name__ == "__main__":
    # prepare_incomplete_pc_samples()
    # loader = infill_atm_dataset_loader(cfg)
    # for idx, data_dict in enumerate(loader):
    #     print(data_dict['padding_mask'].shape)
    #     print(data_dict['filename'])
    #     print(data_dict['padded_partial_point_cloud'].shape)
    #     break

    out_dir = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/ATM_Infill_Dataset/processed_voxels/"
    os.makedirs(out_dir, exist_ok=True)
    all_partial_pc_files = glob.glob(os.path.join(cfg.setup.ATM_INFILL_DATASET_DIR, "*partial.vtp"))
    for pc_file in all_partial_pc_files:
        os.makedirs(out_dir, exist_ok=True)
        print(f"Processing file: {pc_file}")
        process_point_cloud_to_voxels_and_nii_vtp(
            infile=pc_file,
            outdir=out_dir,
            grid_size=512,
            thickness_voxels=8,
            save_npys=False,
            nii_vox_name=os.path.basename(pc_file).replace("_partial.vtp", "_voxel_grid.nii.gz"),
            nii_skel_name=os.path.basename(pc_file).replace("_partial.vtp", "_skeleton.nii.gz"),
            vtp_skel_name=os.path.basename(pc_file).replace("_partial.vtp", "_skeleton.vtp"),
        )

