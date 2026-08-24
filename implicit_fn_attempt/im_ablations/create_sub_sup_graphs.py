import glob
import numpy as np
import pyvista as pv
from tqdm import tqdm

from environment_setup import load_config
from implicit_fn_attempt.im_dataset.sampling_utils import load_unscaled_vtp


def save_point_cloud_vtp(points_xyz: np.ndarray, out_vtp: str):
    """Save Nx3 point cloud as VTK PolyData (.vtp) with vertex cells."""
    cloud = pv.PolyData(points_xyz)
    # Ensure points are treated as vertices (ParaView will still show points without this,
    # but vertices make it explicit)
    verts = np.c_[np.ones(len(points_xyz), dtype=np.int64), np.arange(len(points_xyz), dtype=np.int64)].ravel()
    cloud.verts = verts
    cloud.save(out_vtp)

def downsample_points(points_xyz: np.ndarray, keep_fraction=0.5, seed=0):
    rng = np.random.default_rng(seed)
    n = len(points_xyz)
    k = int(np.round(n * keep_fraction))
    idx = rng.choice(n, size=k, replace=False)
    return points_xyz[idx]

def upsample_points_via_edges(points_xyz: np.ndarray, edges, seed=0):
    """
    Double number of points by adding interpolated points along edges.
    edges: iterable of (u, v) where u,v index into points_xyz.
    Returns (2N x 3) array.
    """
    rng = np.random.default_rng(seed)
    n = len(points_xyz)
    edges = np.array(list(edges), dtype=np.int64)
    if len(edges) == 0:
        raise ValueError("No edges provided for upsampling.")
    new_pts = np.empty((n, 3), dtype=points_xyz.dtype)

    # Sample edges with replacement until we have N new points
    choice = rng.integers(0, len(edges), size=n)
    picked = edges[choice]
    u = picked[:, 0]
    v = picked[:, 1]
    # Linear interpolation parameter; use 0.5 for strict midpoints,
    # or random t in (0,1) for variety.
    t = rng.random(size=n).reshape(-1, 1)  # random along edge
    new_pts[:] = (1.0 - t) * points_xyz[u] + t * points_xyz[v]
    return np.vstack([points_xyz, new_pts])

if __name__ == "__main__":
    # Example usage
    import os

    cfg = load_config()

    centerline_dir = cfg.setup.ALL_CENTERLINES_PATH
    output_dir_subsampled = "/mnt/elephant/chinmay/centerlines_dataset/ablation_centerlines/subsampled"
    output_dir_supersampled = "/mnt/elephant/chinmay/centerlines_dataset/ablation_centerlines/supersampled"
    # Make the directories
    os.makedirs(output_dir_subsampled, exist_ok=True)
    os.makedirs(output_dir_supersampled, exist_ok=True)
    all_centerlines = glob.glob(os.path.join(centerline_dir, "*.vtp"))
    all_atm_centerlines = [x for x in all_centerlines if "ATM" in os.path.basename(x)]
    # We start with downsampling
    for atm_centerline in tqdm(all_atm_centerlines):
        base_name = os.path.basename(atm_centerline)
        graph = load_unscaled_vtp(atm_centerline)
        downsampled = downsample_points(graph.points, keep_fraction=0.5, seed=42)
        out_vtp_path = os.path.join(output_dir_subsampled, base_name)
        save_point_cloud_vtp(downsampled, out_vtp_path)
        # Next, we perform a upsampling by increasing the number of points via edges
        upsampled = upsample_points_via_edges(graph.points,
                                              edges=graph.lines.reshape(-1, 3)[:, 1:],
                                              seed=42)
        out_vtp_path = os.path.join(output_dir_supersampled, base_name)
        save_point_cloud_vtp(upsampled, out_vtp_path)

