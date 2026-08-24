import glob
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import os
import torch
from pytorch3d.loss import chamfer_distance
from scipy.spatial import cKDTree
from tqdm import tqdm
from typing import Dict
import pyvista as pv
import mcubes

from environment_setup import load_config
from implicit_fn_attempt.im_dataset.dataset_factory import create_dataloaders
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp, point_to_graph_distance, \
    get_segment_endpoints_and_kd_tree
from implicit_fn_attempt.im_metrics.cl_dice import ClDiceMetric
from implicit_fn_attempt.im_training.train_utils import get_point_cloud_dir

def iou_computation(
        occ_pc_a: np.ndarray,
        occ_pc_b: np.ndarray
) -> float:
    intersection = np.logical_and(occ_pc_a, occ_pc_b).sum()
    union = np.logical_or(occ_pc_a, occ_pc_b).sum()
    if union == 0:
        return 0.0
    return intersection / union


def compute_chamfer(gt_points: np.ndarray,
                    graph_b_path: str) -> float:
    pts_skel = load_scaled_vtp(graph_b_path).points.astype(np.float32)
    # --- Compute Chamfer via PyTorch3D ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Add batch dimension
    a = torch.from_numpy(gt_points).unsqueeze(0).to(device)
    b = torch.from_numpy(pts_skel).unsqueeze(0).to(device)
    try:
        chamfer, _ = chamfer_distance(a, b)  # symmetric mean‐reduction by default
    except Exception as e:
        # Done since some nodes on the cluster were complaining about it
        print(f"Exception {e} occurred during Chamfer computation on GPU. Switching to CPU.")
        a = a.cpu()
        b = b.cpu()
        chamfer, _ = chamfer_distance(a, b)
    return float(chamfer.item())



class ReconstructionMetricMediator:
    """
    This class mediates the computation of various reconstruction metrics.
    It can be extended to include more metrics as needed.
    """

    def __init__(self, cfg, dataset):
        self.cfg = cfg
        self.dataset = dataset
        self.df_path = self.distance_field_path()
        self.occupancy_threshold = self.cfg.im_configs.training.occupancy_radius
        print(f"Occupancy threshold set to {self.occupancy_threshold}")
        if not os.path.exists(self.df_path):
            print(f"Distance field not found at {self.df_path}. Building it now.")
            self._build_ground_truth_field()

    def distance_field_path(self) -> str:
        base_dir = self.cfg.setup.GT_DISTANCE_FIELD_LOC
        target_type_dir = "occupancy"
        grid_resolution = self.cfg.im_configs.training.num_points_per_axis_sampling
        df_path = os.path.join(base_dir, target_type_dir, f"resolution_{grid_resolution}")
        is_ablate_pseudo_rad = self.cfg.im_configs.training.ablate_pseudo_rad_effects
        if is_ablate_pseudo_rad:
            rad_value = self.cfg.im_configs.training.occupancy_radius
            assert rad_value != 0.016, "If ablation is on, occupancy radius must be different from default 0.016"
            assert self.cfg.im_configs.training.use_precomputed_gt_distance, \
                "Precomputed GT distance field must be used when ablating pseudo-radias effects."
            df_path = os.path.join(df_path, f"_occ_radius_{rad_value}")
        # df_path = "/home/chinmayp/workspace/vessel_mae/implicit_fn_attempt/im_training/gt_distance_fields/occupancy/resolution_256"
        return df_path

    def compute_metrics(self, prediction_dir, filter_string=None) -> Dict[str, float]:
        chamfer_dist_arr, iou_arr, cl_dice_arr = [], [], []
        metric = ClDiceMetric()
        # Now, we start the computation process
        # Check if the distance field exists and if it contains all the required files
        prediction_files = glob.glob(os.path.join(prediction_dir, "*graph.vtp"))
        # Let us filter based on the dataset files
        if filter_string is not None:
            prediction_files = [x for x in prediction_files if filter_string in os.path.basename(x)]
        self.validate_distance_field(prediction_files=prediction_files)
        # We compute Betti erros only if we are not in inference mode
        # The process is computationally expensive, so we skip it in validation
        for abs_filename in tqdm(prediction_files):
            filename = os.path.basename(abs_filename)  # Get the filename to compare
            # Chamfer distance
            chamfer_dist = compute_chamfer(np.load(os.path.join(self.distance_field_path(), filename.replace(".vtp", "_pc.npy"))),
                                           os.path.join(prediction_dir, filename.replace(".vtp", "_skeleton.vtp")))
            chamfer_dist_arr.append(chamfer_dist)

            # We load the "labels" that have been pre-computed
            labels = nib.load(os.path.join(self.df_path, filename.replace(".vtp", ".nii.gz"))).get_fdata()
            # iou computation
            predicted_field = nib.load(
                os.path.join(prediction_dir, filename.replace(".vtp", ".nii.gz"))).get_fdata()
                # os.path.join(prediction_dir, filename)).get_fdata()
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
            print(f"\n{filename} => Chamfer Distance: {chamfer_dist:.6f}, IoU: {iou:.6f}, ClDice: {cl_dice:.6f}", sep="")


        # Aggregate the results
        chamfer_dist_mean, iou_mean, cl_dice_mean = np.mean(chamfer_dist_arr), np.mean(iou_arr), np.mean(cl_dice_arr)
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

    def _build_ground_truth_field(self, missing_samples=None):
        os.makedirs(self.df_path, exist_ok=True)
        print("Building Ground truth field...")

        # --- grid setup ---
        grid_resolution = self.cfg.im_configs.training.num_points_per_axis_sampling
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
            remaining_idx = [idx for idx in range(len(self.dataset)) if self.dataset[idx]["filename"] in missing_samples]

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

            # --- labels / saving (compact) ---
            labels = (dists <= self.occupancy_threshold)
            labels_3d = labels.reshape((n, n, n))
            affine = np.eye(4, dtype=np.float32)
            # Save as uint8 to minimize RAM/disk; nibabel will memmap when reloading
            img = nib.Nifti1Image(labels_3d.astype(np.uint8, copy=False), affine)
            nib.save(img, os.path.join(self.distance_field_path(), filename.replace(".vtp", ".nii.gz")))

            # Save the precomputed point cloud for Chamfer (float32)
            np.save(os.path.join(self.distance_field_path(), filename.replace(".vtp", "_pc.npy")),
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
                os.path.join(self.distance_field_path(), filename)
            )


    def validate_distance_field(self, prediction_files):
        # We check if all the required files of the dataset are present in the distance field directory
        missing_files = []
        for abs_filename in tqdm(prediction_files):
            filename = os.path.basename(abs_filename)
            if not os.path.exists(os.path.join(self.df_path, filename.replace(".vtp", ".nii.gz"))):
                missing_files.append(filename)
        if len(missing_files) > 0:
            print(f"Missing distance field files for: {', '.join(missing_files)}")
            raise ValueError("DF computed for different dataset or resolution. Please re-run the distance field generation.")
        print("Found the distance field. No need to generate again. Proceeding with the evaluation.")


if __name__ == '__main__':
    cfg = load_config()
    cfg.im_configs.training.model_name = "vessel_tok"
    cfg.im_configs.training.is_baseline = False

    # The normal evaluation process
    pc_dir = get_point_cloud_dir(cfg=cfg, is_eval=True)
    target_dir = os.path.join(pc_dir, "test_check", "epoch_inference")
    # target_dir = "/home/chinmayp/workspace/my_explorations/vesse_baselines/VesselGPT-MICCAI/generated/clean/test/output_vtp_atm/fixed_rad_graphs_aligned"  #volumes
    print(f"Using target dir: {target_dir} for evaluation.")
    _, _, test_loader, all_loader = create_dataloaders(batch_size=1, cfg=cfg, is_diffusion_dataset=True,
                                                      is_eval=True)
    if cfg.im_configs.dataset.test_dataset is not None:
        print(f"Switching from {cfg.im_configs.dataset.dataset_type} to {cfg.im_configs.dataset.test_dataset}")
        print(f"Using the whole of {cfg.im_configs.dataset.test_dataset} for evaluation.")
        test_loader = all_loader

    metric_mediator = ReconstructionMetricMediator(cfg=cfg, dataset=test_loader.dataset)

    for filter_string in ["ATM", "AIIB", "COSTA", "HiPaS", "PARSE", "Pulmonary"]:
        output = metric_mediator.compute_metrics(prediction_dir=target_dir, filter_string=filter_string)
        for k, v in output.items():
            print(f"{k}: {v:.5f}")
