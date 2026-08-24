import glob
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict

import mcubes
import nibabel as nib
import numpy as np
import pyvista as pv
import torch
from pytorch3d.loss import chamfer_distance
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize_3d
from tqdm import tqdm

from environment_setup import load_config
from implicit_fn_attempt.im_dataset.dataset_factory import create_dataloaders
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp, point_to_graph_distance, \
    get_segment_endpoints_and_kd_tree, load_unscaled_vtp
from implicit_fn_attempt.im_metrics.cl_dice import ClDiceMetric


def cl_score(v, s):
    """[this function computes the skeleton volume overlap]
    Args:
        v ([bool]): [image]
        s ([bool]): [skeleton]
    Returns:
        [float]: [computed skeleton volume intersection]
    """
    return np.sum(v * s) / np.sum(s)

def cl_dice_with_voreen(v_pred, v_label, skeleton_pred):
    tprec = cl_score(v_pred, skeletonize_3d(v_label))
    tsens = cl_score(v_label, skeleton_pred)
    return 2 * tprec * tsens / (tprec + tsens)


def iou_computation(
        occ_pc_a: np.ndarray,
        occ_pc_b: np.ndarray
) -> float:
    intersection = np.logical_and(occ_pc_a, occ_pc_b).sum()
    union = np.logical_or(occ_pc_a, occ_pc_b).sum()
    if union == 0:
        return 0.0
    return intersection / union


class ReconstructionMetricAtDiffResMediator:
    """
    This class mediates the computation of various reconstruction metrics.
    It can be extended to include more metrics as needed.
    """

    def __init__(self, cfg, dataset, res):
        self.cfg = cfg
        self.dataset = dataset
        self.df_path = self.distance_field_path(res)
        self.occupancy_threshold = self.cfg.im_configs.training.occupancy_radius
        print(f"Occupancy threshold set to {self.occupancy_threshold}")
        if not os.path.exists(self.df_path):
            print(f"Distance field not found at {self.df_path}. Building it now.")
            self._build_ground_truth_field(grid_resolution=res)


    def distance_field_path(self, res) -> str:
        base_dir = self.cfg.setup.GT_DISTANCE_FIELD_LOC
        # We make sure to create another directory so that we do not end up mixing ablations with the original.
        base_dir = os.path.join(base_dir, "ablation_recons_metric_at_diff_res")
        target_type_dir = "occupancy"
        df_path = os.path.join(base_dir, target_type_dir, f"resolution_{res}")
        return df_path

    def compute_metrics(self, voreen_skeleton_dir, volume_dir, res) -> Dict[str, float]:
        iou_arr, cl_dice_arr, = [], []
        # We get the nii files.
        prediction_files = glob.glob(os.path.join(volume_dir, "*nii.gz"))
        for abs_filename in tqdm(prediction_files):
            filename = os.path.basename(abs_filename)  # Get the filename to compare
            # Load the occupancy file
            pred_occ_field = nib.load(abs_filename).get_fdata() > 0.5  # Thresholding at 0.5 to get binary occupancy
            # We load the "labels" that have been pre-computed
            labels = nib.load(os.path.join(self.df_path, filename)).get_fdata()
            # iou computation
            iou = iou_computation(labels.astype(bool), pred_occ_field.astype(bool))
            iou_arr.append(iou)

            # cl-dice computation
            skeleton_file = os.path.join(voreen_skeleton_dir, filename.replace("_graph.nii.gz", "_binary_binary.nii.gz"))
            skeleton_points = nib.load(skeleton_file).get_fdata()
            cl_dice = cl_dice_with_voreen(v_pred=pred_occ_field, v_label=labels.astype(bool),
                                          skeleton_pred=skeleton_points)

            if np.isnan(cl_dice):
                cl_dice = 0.0

            cl_dice_arr.append(cl_dice)
            # Let us print the results
            print(f"\n{filename} => IoU: {iou:.6f}, ClDice: {cl_dice:.6f}", sep="")

        # Aggregate the results
        iou_mean, cl_dice_mean = np.mean(iou_arr), np.mean(cl_dice_arr)
        # Let us also include the variance
        iou_var, cl_dice_var = np.var(iou_arr), np.var(cl_dice_arr)
        result_dict = {
            "iou": iou_mean.item(),
            "cl_dice": cl_dice_mean.item(),
            "iou_var": iou_var.item(),
            "cl_dice_var": cl_dice_var.item()
        }
        return result_dict

    def _build_ground_truth_field(self, grid_resolution, missing_samples=None):
        os.makedirs(self.df_path, exist_ok=True)
        print(f"Building Ground truth field at resolution {grid_resolution}")

        self.generate_occupancy_vol(grid_resolution, missing_samples)

    def generate_occupancy_vol(self, grid_resolution, missing_samples):
        # --- grid setup ---
        xs = np.linspace(-1, 1, grid_resolution, dtype=np.float32)
        ys = np.linspace(-1, 1, grid_resolution, dtype=np.float32)
        zs = np.linspace(-1, 1, grid_resolution, dtype=np.float32)
        n = grid_resolution
        n_pts = n * n * n
        # choose a reasonable parallelism and chunking (bounded memory)
        num_workers = min(16, os.cpu_count() or 1)
        target_chunks = num_workers * 4
        chunk_size = (n_pts + target_chunks - 1) // target_chunks

        def range_chunks(total, step):
            s = 0
            while s < total:
                e = min(s + step, total)
                yield (s, e)
                s = e

        # Filter to keep only those files that are missing
        remaining_idx = None
        if missing_samples is not None:
            remaining_idx = [idx for idx in range(len(self.dataset)) if
                             self.dataset[idx]["filename"] in missing_samples]
        for idx in tqdm(range(len(self.dataset))):
            if remaining_idx is not None and idx not in remaining_idx:
                # We have already processed this sample
                continue
            data_dict = self.dataset[idx]
            filename = data_dict["filename"]

            # Per-sample geometry (compact dtypes)
            if "P0" in data_dict and "P1" in data_dict:
                # For skeleton-based datasets
                P0 = np.asarray(data_dict["P0"].numpy(), dtype=np.float32, order="C")
                P1 = np.asarray(data_dict["P1"].numpy(), dtype=np.float32, order="C")
                kd_tree = self.dataset.kd_trees[filename]
                tree_segs = self.dataset.segment_kd_trees[filename]["tree_seg"]
            else:
                # The values are not present. We need to load them explicitly
                graph = load_scaled_vtp(os.path.join(self.cfg.setup.ALL_CENTERLINES_PATH, filename))
                P0, P1, tree_segs = get_segment_endpoints_and_kd_tree(mesh=graph)
                kd_tree = cKDTree(graph.points)

            # Preallocate outputs (flat)
            dists = np.empty((n_pts,), dtype=np.float32)

            # Worker that computes a flat range [s:e) without building a giant grid
            def process_range(se):
                s, e = se
                idxs = np.arange(s, e, dtype=np.int64)
                ix, iy, iz = np.unravel_index(idxs, (n, n, n), order="C")
                pts = np.empty((idxs.size, 3), dtype=np.float32)
                pts[:, 0] = xs[ix]
                pts[:, 1] = ys[iy]
                pts[:, 2] = zs[iz]
                d, v, _ = point_to_graph_distance(pts, P0, P1, kd_tree, tree_segs)
                d = d.astype(np.float32, copy=False)
                return d, None

            # Bounded parallel map; all submissions happen inside the 'with' block
            with ThreadPoolExecutor(max_workers=num_workers) as ex:
                # Iterate results in the same order as the input slices and fill buffers in-place
                for (s, e), (di, vi) in zip(range_chunks(n_pts, chunk_size),
                                            ex.map(process_range, range_chunks(n_pts, chunk_size))):
                    dists[s:e] = di

            labels = (dists <= self.occupancy_threshold)
            labels_3d = labels.reshape((n, n, n))
            affine = np.eye(4, dtype=np.float32)
            # Save as uint8 to minimize RAM/disk; nibabel will memmap when reloading
            img = nib.Nifti1Image(labels_3d.astype(np.uint8, copy=False), affine)
            nib.save(img,
                     os.path.join(self.distance_field_path(res=grid_resolution), filename.replace(".vtp", ".nii.gz")))

            # Save the precomputed point cloud for Chamfer (float32)
            np.save(os.path.join(self.distance_field_path(res=grid_resolution), filename.replace(".vtp", "_pc.npy")),
                    np.asarray(data_dict["point_cloud"].numpy(), dtype=np.float32, order="C"))

            # --- marching cubes mesh (from distances) ---
            dists_3d = dists.reshape((n, n, n))
            verts, faces = mcubes.marching_cubes(dists_3d, self.occupancy_threshold)

            # Map voxel coords [-1,1] (keep your original spacing convention)
            l = h = w = grid_resolution
            dx, dy, dz = 1.0 / l, 1.0 / h, 1.0 / w
            verts_world = np.empty_like(verts, dtype=np.float32)
            verts_world[:, 0] = verts[:, 0] * dx - 1.0
            verts_world[:, 1] = verts[:, 1] * dy - 1.0
            verts_world[:, 2] = verts[:, 2] * dz - 1.0

            faces_with_counts = np.hstack([
                np.full((faces.shape[0], 1), 3, dtype=np.int64),
                faces.astype(np.int64, copy=False)
            ]).ravel()

            pv.PolyData(verts_world, faces=faces_with_counts).save(
                os.path.join(self.distance_field_path(res=grid_resolution), filename)
            )


if __name__ == '__main__':
    cfg = load_config()
    # We need to hard code some values here
    cfg.im_configs.training.model_name = "vessel_tok"
    cfg.im_configs.training.is_baseline = False
    cfg.im_configs.dataset.dataset_type = "atm"
    _, _, test_loader, all_loader = create_dataloaders(batch_size=1, cfg=cfg, is_diffusion_dataset=True,
                                                       is_eval=True)
    if cfg.im_configs.dataset.test_dataset is not None:
        print(f"Switching from {cfg.im_configs.dataset.dataset_type} to {cfg.im_configs.dataset.test_dataset}")
        print(f"Using the whole of {cfg.im_configs.dataset.test_dataset} for evaluation.")
        test_loader = all_loader

    grid_resolution = 512
    threshold = 0.5
    prediction_volume_dir = "/mnt/cheetah/chinmay/vessel_tok/threshold_ablation/ours/threshold_0.5"
    skeleton_dir = "/mnt/cheetah/chinmay/vessel_tok/threshold_ablation/ours/voreen_threshold_0.5/voreen_voxel"
    print(f"Using target dir: {skeleton_dir} for evaluation.")
    metric_mediator = ReconstructionMetricAtDiffResMediator(cfg=cfg, dataset=test_loader.dataset,
                                                            res=grid_resolution)
    output = metric_mediator.compute_metrics(voreen_skeleton_dir=skeleton_dir,
                                             volume_dir=prediction_volume_dir,
                                             res=grid_resolution)
    for k, v in output.items():
        print(f"{k}: {v:.5f}")
