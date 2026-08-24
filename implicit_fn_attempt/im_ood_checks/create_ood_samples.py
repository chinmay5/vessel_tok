from __future__ import annotations

import glob
import os.path
from concurrent.futures import ThreadPoolExecutor

import nibabel
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from tqdm import tqdm
import mcubes

from environment_setup import load_config, PROJECT_ROOT_DIR
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp, load_unscaled_vtp, \
    get_segment_endpoints_and_kd_tree, point_to_graph_distance
# from implicit_fn_attempt.im_metrics.compute_recons_metric import ReconstructionMetricMediator
from utils.file_utils import load_pickle

cfg = load_config()

# Let us define a global base dir for all the utility functions here
DATASET_NAME = "topcow"  # atm/costa/topcow
save_dir = os.path.join(PROJECT_ROOT_DIR, "ood_checks", DATASET_NAME)
os.makedirs(save_dir, exist_ok=True)
vtps_save_path = os.path.join(save_dir, "vtps")
os.makedirs(vtps_save_path, exist_ok=True)
rendering_save_path = os.path.join(save_dir, "rendering")
os.makedirs(rendering_save_path, exist_ok=True)


def clip_vtp_by_plane(
    graph: pv.Dataset,
    vtp_filename: str,
    invert: bool = True,
):
    """
    Clip a VTP (vtkPolyData) by a plane.

    Parameters
    ----------
    graph : pyvista.Dataset
        The mesh to be clipped.
    save_dir : str
        Directory to save the clipped mesh.
    vtp_filename : str
        Original VTP filename (used for naming output).
    invert : bool
        If True (default), keep the side opposite the normal (ParaView’s “Invert” option).
        If False, keep the +normal side.

    Returns
    -------
    clipped : pyvista.Dataset
        The clipped mesh.
    """
    origin = graph.center + np.asarray([-0.1, 0.0, 0.0])
    normal = (1.0, 0.0, 0.0)
    clipped = graph.clip(normal=normal, origin=origin, invert=False).clean()
    basename = os.path.basename(vtp_filename)
    suffix = "_inverted" if invert else "_plain"
    out_vtp = basename.replace("_graph.vtp", f"{suffix}_clipped_graph.vtp")
    save_path = os.path.join(vtps_save_path, out_vtp)
    clipped.save(save_path)
    print(f"Saved: {save_path}")
    return clipped


def crate_half_sets():
    base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
    data = load_pickle(os.path.join(base_location, f"test_{DATASET_NAME}_files.pkl"))  # train_im_files.pkl
    # Let us perform the chopping for each of the samples one by one.
    for filename in data:
        graph = load_scaled_vtp(filename=filename)
        clip_vtp_by_plane(graph=graph, vtp_filename=filename, invert=True)


# # We also need the rendering for these VTPs. We shall do it in a smart but very hacky way.
class HalfSurfaceRenderer:
    def __init__(self, cfg, input_dir, dest_folder):
        self.cfg = cfg
        self.dest_folder = dest_folder
        self.input_dir = input_dir
        self.occupancy_threshold = self.cfg.im_configs.training.occupancy_radius
        assert self.occupancy_threshold == 0.016, "Do you want to use a different radius from 0.016???"
        self.process()

    def process(self):
        all_inputs = glob.glob(os.path.join(self.input_dir, "*.vtp"))
        # We check if all the inputs have been processed already.
        missing_files = []
        for input_vtp in all_inputs:
            out_basename = os.path.basename(input_vtp)
            out_file = os.path.join(self.dest_folder, out_basename)
            # ATM2022_ATM_070_0000_graph_inverted_clipped.vtp
            if not os.path.exists(out_file):
                missing_files.append(os.path.basename(input_vtp))
        print(f"Found {len(missing_files)} files to process out of {len(all_inputs)}")
        # 
        # Now, we need to process the missing files only.
        self._build_ground_truth_field(missing_files)

    def _build_ground_truth_field(self, missing_files_list):
        if len(missing_files_list) == 0:
            print("No need to regenerate the files.")
            return
        os.makedirs(self.dest_folder, exist_ok=True)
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

        for filename in tqdm(missing_files_list):
            # We need to load the graph
            half_graph = load_unscaled_vtp(filename=os.path.join(self.input_dir, filename))
            # Per-sample geometry (compact dtypes)
            P0, P1, tree_segs = get_segment_endpoints_and_kd_tree(mesh=half_graph)
            kd_tree = cKDTree(half_graph.points)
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
            img = nibabel.Nifti1Image(labels_3d.astype(np.uint8, copy=False), affine)
            nibabel.save(img, os.path.join(self.dest_folder, filename.replace(".vtp", ".nii.gz")))

            # Save the precomputed point cloud for Chamfer (float32)
            np.save(os.path.join(self.dest_folder, filename.replace(".vtp", "_pc.npy")),
                    np.asarray(half_graph.points, dtype=np.float32, order="C"))

            # --- marching cubes mesh (from distances) ---
            dists_3d = dists.reshape((n, n, n))
            verts, faces = mcubes.marching_cubes(dists_3d, self.occupancy_threshold)

            # Map voxel coords [-1,1] (keep your original spacing convention)
            l = h = w = grid_resolution
            dx, dy, dz = 2.0 / l, 2.0 / h, 2.0 / w
            verts_world = np.empty_like(verts, dtype=np.float32)
            verts_world[:, 0] = verts[:, 0] * dx - 1.0
            verts_world[:, 1] = verts[:, 1] * dy - 1.0
            verts_world[:, 2] = verts[:, 2] * dz - 1.0

            faces_with_counts = np.hstack([
                np.full((faces.shape[0], 1), 3, dtype=np.int64),
                faces.astype(np.int64, copy=False)
            ]).ravel()

            pv.PolyData(verts_world, faces=faces_with_counts).save(os.path.join(self.dest_folder, filename))


# Create a TopCoW dataset to behave as an OOD dataset for evaluation.
def get_top_cow_samples(topcow_dir: str):
    data = glob.glob(os.path.join(topcow_dir, "topcow*.vtp"))
    top_cow_samples = [sample for sample in data if "topcow" in sample.lower()]
    print(f"Found {len(top_cow_samples)} TopCoW samples for OOD evaluation.")
    for sample in top_cow_samples:
        basename = os.path.basename(sample)
        dest_path = os.path.join(vtps_save_path, basename.replace(".vtp", "_graph.vtp")) # Done to be compatible with existing naming.
        # We copy the scaled version of the topcow files.
        # Scaling makes it easier to debug and aligns with the existing pipeline.
        if not os.path.exists(dest_path):
            scaled_top_cow = load_scaled_vtp(filename=sample)
            scaled_top_cow.save(dest_path)
            print(f"Saved scaled TopCoW sample to: {dest_path}")
        else:
            print(f"Scaled file already exists: {dest_path}")
    print("All scaled files processed.")



if __name__ == "__main__":
    import os
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    # crate_half_sets()
    # get_top_cow_samples(topcow_dir="/mnt/elephant/chinmay/centerlines_dataset/atm_and_topcow")
    sr = HalfSurfaceRenderer(cfg=cfg, input_dir=vtps_save_path, dest_folder=rendering_save_path)
