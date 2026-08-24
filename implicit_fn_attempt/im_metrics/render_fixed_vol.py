import glob
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import os
from scipy.spatial import cKDTree
from tqdm import tqdm
import pyvista as pv
import mcubes

from environment_setup import load_config
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp, point_to_graph_distance, \
    get_segment_endpoints_and_kd_tree

class FixedVolumeRenderer:
    """
    This class mediates the computation of various reconstruction metrics.
    It can be extended to include more metrics as needed.
    """

    def __init__(self, cfg, base_folder, dest_dir_base):
        self.base_folder = base_folder
        self.cfg = cfg
        self.occupancy_threshold = self.cfg.im_configs.training.occupancy_radius
        print(f"Occupancy threshold set to {self.occupancy_threshold}")
        self.dest_dir = dest_dir_base
        self._build_ground_truth_field()

    def distance_field_path(self) -> str:
        target_type_dir = "occupancy"
        grid_resolution = self.cfg.im_configs.training.num_points_per_axis_sampling
        occupancy_radius = self.cfg.im_configs.training.occupancy_radius
        df_path = os.path.join(self.dest_dir, target_type_dir, f"resolution_{grid_resolution}", f"_occ_radius_{occupancy_radius}", "graph_data")
        return df_path

    def _build_ground_truth_field(self):
        self.df_path = self.distance_field_path()
        if os.path.exists(self.df_path):
            print("Rendered volume already exists. Skipping the rendering step. Please delete the folder if you want to re-generate.")
            return
        os.makedirs(self.df_path)
        print("Building Ground truth field...")
        all_vtp_samples = glob.glob(os.path.join(self.base_folder, "*.vtp"))

        print("We stick with only ATM samples for now...")
        all_vtp_samples = [f for f in all_vtp_samples if ("ATM" in os.path.basename(f))]

        # --- grid setup ---
        grid_resolution = self.cfg.im_configs.training.num_points_per_axis_sampling
        xs = np.linspace(-1, 1, grid_resolution, dtype=np.float32)
        ys = np.linspace(-1, 1, grid_resolution, dtype=np.float32)
        zs = np.linspace(-1, 1, grid_resolution, dtype=np.float32)
        n = grid_resolution
        n_pts = n * n * n

        # choose a reasonable parallelism and chunking (bounded memory)
        num_workers = min(4, os.cpu_count() or 1)
        target_chunks = num_workers * 4
        chunk_size = (n_pts + target_chunks - 1) // target_chunks

        def range_chunks(total, step):
            s = 0
            while s < total:
                e = min(s + step, total)
                yield (s, e)
                s = e

        for abs_filename in tqdm(all_vtp_samples):
            filename = os.path.basename(abs_filename)
            mesh = load_scaled_vtp(os.path.join(self.cfg.setup.ALL_CENTERLINES_PATH, filename))
            kd_tree = cKDTree(mesh.points)
            P0, P1, tree_segs = get_segment_endpoints_and_kd_tree(mesh=mesh)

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
            nib.save(img, os.path.join(self.df_path, filename.replace(".vtp", ".nii.gz")))

            # Save the precomputed point cloud for Chamfer (float32)
            # np.save(os.path.join(self.df_path, filename.replace(".vtp", "_pc.npy")),
            #         np.asarray(np.asarray(mesh.points), dtype=np.float32, order="C"))

            # --- marching cubes mesh (from distances) ---
            dists_3d = dists.reshape((n, n, n))
            verts, faces = mcubes.marching_cubes(dists_3d, self.occupancy_threshold)

            # We do not change to world coordinates but instead, stay in [-1,1]^3
            # Map voxel coords [-1,1] (keep your original spacing convention)
            dx = 2.0 / (grid_resolution - 1)
            dy = 2.0 / (grid_resolution - 1)
            dz = 2.0 / (grid_resolution - 1)

            verts_world = np.empty_like(verts, dtype=np.float32)
            # Since the origin is at [-1,-1,-1] in world coords
            verts_world[:, 0] = verts[:, 0] * dx - 1.0
            verts_world[:, 1] = verts[:, 1] * dy - 1.0
            verts_world[:, 2] = verts[:, 2] * dz - 1.0

            faces_with_counts = np.hstack([
                np.full((faces.shape[0], 1), 3, dtype=np.int64),
                faces.astype(np.int64, copy=False)
            ]).ravel()

            pv.PolyData(verts_world, faces=faces_with_counts).save(
                os.path.join(self.df_path, filename)
            )


if __name__ == '__main__':
    import os
    # export OMP_NUM_THREADS=4
    # export MKL_NUM_THREADS=4
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    cfg = load_config()
    base_folder = cfg.setup.ALL_CENTERLINES_PATH
    dest_folder_base = cfg.setup.MC_MESH_PATH

    # Explicit overrides for this rendering step (as in your original script)
    cfg.im_configs.training.num_points_per_axis_sampling = 512
    cfg.im_configs.training.occupancy_radius = 0.008

    os.makedirs(dest_folder_base, exist_ok=True)
    renderer = FixedVolumeRenderer(cfg=cfg, base_folder=base_folder, dest_dir_base=dest_folder_base)

