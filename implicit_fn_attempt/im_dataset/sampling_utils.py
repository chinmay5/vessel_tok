import math
import os
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import torch
import torch_geometric
from matplotlib import pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from torch_geometric.utils import degree
from typing import Union, Tuple
import mcubes

def farthest_point_sample_non_batched(xyz: np.ndarray, npoint: int) -> np.ndarray:
    """
    Input:
        xyz: pointcloud data, [N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [npoint]
    """
    N, C = xyz.shape
    if npoint > N:
        return np.arange(N, dtype=int)  # All the points are valid. We need not subsample.
    centroids = np.zeros(npoint, dtype=int)
    distance = np.ones(N) * 1e10
    farthest = np.random.randint(0, N, (1,),
                                 dtype=int)  # FPS is determninistic in nature. This line introduces randomness in choosing the start point.
    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest, :]
        dist = np.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance, axis=-1)
    return centroids


def load_scaled_vtp(filename: str) -> pv.DataSet:
    mesh = pv.read(filename)
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds

    # 2) Compute center of the bounding box
    center = np.array([
        (xmax + xmin) / 2.0,
        (ymax + ymin) / 2.0,
        (zmax + zmin) / 2.0
    ], dtype=float)

    # 3) Translate so center → origin
    mesh.points -= center

    # 4) Compute half‐extents, then pick the largest one for isotropic scale
    half_extents = np.array([
        (xmax - xmin) / 2.0,
        (ymax - ymin) / 2.0,
        (zmax - zmin) / 2.0
    ], dtype=float)
    scale = half_extents.max()
    mesh.points /= scale  # now all coords ∈ [−1,1], aspect ratio preserved
    # Let us use a fixed radius value for occupancy. This gives a notion of thickness to the centerlines
    if 'avg_radius' in mesh.cell_data:
        scaled_radius = mesh.cell_data['avg_radius'] / scale
        mesh.cell_data['avg_radius'] = scaled_radius
    return mesh


def load_unscaled_vtp(filename: str) -> pv.DataSet:
    """
    A utility function to load vtps that are derived from a vtp file.
    Hence, we can not arbitrarily scale them. The arbitrary scaling if done, would lead
    to misliagnment issues.
    :param filename:
    :return:
    """
    graph = pv.read(filename)
    # Let us use a fixed radius value for occupancy. This gives a notion of thickness to the centerlines
    return graph


def save_vtp(mesh: pv.DataSet, save_dir: str, filename: str):
    """
    Save the mesh to a VTP file.
    """
    mesh.save(os.path.join(save_dir, os.path.basename(filename)))


# Data augmentation through rotation of the point cloud
def rotate_point_cloud(point_cloud, angle_range=(-15, 15)) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rotates the given point cloud by a random angle within the specified range (in degrees) about the z-axis.

    Args:
        point_cloud (np.ndarray): Input point cloud of shape (N, 3).
        angle_range (tuple): Minimum and maximum angles (in degrees) to sample the rotation angle.

    Returns:
        np.ndarray: The rotated point cloud of shape (N, 3).
    """
    # 1) Random Euler angles for X, Y, Z axes
    # 1) Sample random Euler angles for X, Y, Z rotations
    angles_deg = np.random.uniform(low=angle_range[0], high=angle_range[1], size=3)
    angles = angles_deg * (math.pi / 180.0)
    cx, sx = np.cos(angles[0]), np.sin(angles[0])
    cy, sy = np.cos(angles[1]), np.sin(angles[1])
    cz, sz = np.cos(angles[2]), np.sin(angles[2])

    # 2) Build the three rotation matrices
    Rx = np.array([[1, 0, 0],
                   [0, cx, -sx],
                   [0, sx, cx]])
    Ry = np.array([[cy, 0, sy],
                   [0, 1, 0],
                   [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0],
                   [sz, cz, 0],
                   [0, 0, 1]])

    # 3) Combine them: first Rx, then Ry, then Rz
    rotation_matrix = Rz @ Ry @ Rx

    assert np.allclose(rotation_matrix @ rotation_matrix.T, np.eye(
        3)), f"Rotation matrix should be orthogonal.\n Value is {rotation_matrix @ rotation_matrix.T}"
    rotated_pc, com = rotate_pc_using_rotation_matrix(point_cloud, rotation_matrix)
    return rotated_pc, rotation_matrix, com  # Translate back to original position


def rotate_pc_using_rotation_matrix(point_cloud, rotation_matrix):
    com = np.mean(point_cloud, axis=0)
    point_cloud -= com
    assert np.isclose(point_cloud.mean(axis=0), [0., 0.,
                                                 0.],
                      atol=1e-6).all(), f"Point cloud should be centered at the origin.\n Value is {point_cloud.mean(axis=0)} "
    # Multiply each point with the rotation matrix (dot product)
    rotated_pc = point_cloud @ rotation_matrix + com
    return rotated_pc, com


# Now, we can check the sampling code
def grid_sampling(num_points_per_axis: Union[int, Tuple[int, int, int]]) -> torch.Tensor:
    """
    Generate a regular grid of sample points in the volume [-1, 1]^3.

    Args:
        num_points_per_axis (int): Number of points along each axis.

    Returns:
        np.ndarray: Array of shape (num_points_per_axis^3, 3) containing grid points.
    """
    if isinstance(num_points_per_axis, int):
        xs = torch.linspace(-1, 1, num_points_per_axis)
        ys = torch.linspace(-1, 1, num_points_per_axis)
        zs = torch.linspace(-1, 1, num_points_per_axis)
    else:
        xs = torch.linspace(-1, 1, num_points_per_axis[0])
        ys = torch.linspace(-1, 1, num_points_per_axis[1])
        zs = torch.linspace(-1, 1, num_points_per_axis[2])
    x, y, z = torch.meshgrid(xs, ys, zs, indexing='ij')  # Making it consistent with numpy
    grid_points = torch.stack((x.ravel(), y.ravel(), z.ravel()), dim=-1)
    return grid_points


def get_segment_endpoints_and_kd_tree(mesh: pv.PolyData) -> Tuple[np.ndarray, np.ndarray, cKDTree]:
    conn = mesh.lines.reshape(-1, 3)[:, 1:3]
    P0 = mesh.points[conn[:, 0]]
    P1 = mesh.points[conn[:, 1]]
    midpoints = (P0 + P1) * 0.5
    tree_seg = cKDTree(midpoints)
    return P0, P1, tree_seg

def point_to_graph_distance(pts, P0, P1, tree_vert, tree_seg)-> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Distance computation

    def point_to_graph_vector_field(
            pts: np.ndarray,  # (N,3) query points
            P0: np.ndarray,  # (E,3) segment start points
            P1: np.ndarray,  # (E,3) segment end points
            tree_vert: cKDTree,  # KDTree built on all graph vertices
            tree_seg: cKDTree,  # KDTree built on segment midpoints
            k: int = 10  # number of candidate segments to consider
    ) -> (np.ndarray, np.ndarray, np.ndarray):
        """
        For each query point q_i, find the closest point x*_i on the
        graph (vertices + line segments), and compute:
            distance_i = ||q_i - x*_i||
            vec_i      = x*_i - q_i

        Returns:
          distances: (N,)    Euclidean distances
          vectors:   (N,3)   displacement vectors toward the graph
          closest:   (N,3)   the actual closest points x*_i
        """
        N = pts.shape[0]

        # 1) Nearest‐vertex
        d_vert, idx_vert = tree_vert.query(pts, k=1)  # (N,), (N,)
        P_vert = tree_vert.data[idx_vert]  # (N,3)

        # 2) Candidate segments via midpoints
        _, idx_segs = tree_seg.query(pts, k=k)  # (N,k) indices into segment arrays
        if k == 1:
            idx_segs = idx_segs[:, None]

        # Gather segment endpoints
        P0_k = P0[idx_segs]  # (N,k,3)
        P1_k = P1[idx_segs]  # (N,k,3)

        # 3) Project onto each segment
        v = P1_k - P0_k  # (N,k,3)
        denom = np.einsum('nkj,nkj->nk', v, v)  # (N,k)
        denom = np.maximum(denom, 1e-12)  # avoid div0

        q_rel = pts[:, None, :] - P0_k  # (N,k,3)
        t = np.einsum('nkj,nkj->nk', q_rel, v) / denom
        t_cl = np.clip(t, 0.0, 1.0)[..., None]  # (N,k,1)

        proj = P0_k + t_cl * v  # (N,k,3) projected points
        d_segs = np.linalg.norm(pts[:, None, :] - proj, axis=2)  # (N,k)

        # 4) Find per‐point closest segment projection
        idx_min = d_segs.argmin(axis=1)  # (N,)
        d_seg = d_segs[np.arange(N), idx_min]  # (N,)
        P_seg = proj[np.arange(N), idx_min]  # (N,3)

        # 5) Choose between vertex and segment
        use_vert = d_vert <= d_seg  # (N,) boolean

        distances = np.where(use_vert, d_vert, d_seg)  # (N,)
        closest = np.where(use_vert[:, None], P_vert, P_seg)  # (N,3)
        vectors = closest - pts  # (N,3)  # surface - query points

        return distances, vectors, closest

    # Compute pruned distances:
    distances, q_delta, surface_point = point_to_graph_vector_field(
        pts, P0, P1,
        tree_vert, tree_seg,
        k=5  # tune this for speed vs accuracy
    )
    return distances, q_delta, surface_point


def clamp_vector_magnitude(vectors: np.ndarray, max_mag: float = 0.2, eps: float = 1e-8) -> np.ndarray:
    # Compute per-vector magnitudes: shape (..., 1)
    mag = np.linalg.norm(vectors, axis=-1, keepdims=True)
    # Compute scale factors: if mag>max_mag → scale down to max_mag/mag, else 1
    scale = np.where(
        mag > max_mag,
        max_mag / (mag + eps),
        np.ones_like(mag)
    )
    # Apply scaling
    return vectors * scale


def surface_occupancy_sampling(points: np.ndarray, num_samples: int, kd_tree: cKDTree,
                               tree_segs: cKDTree, P0: np.ndarray, P1: np.ndarray,
                               surface_band: float, rotation_matrix: np.ndarray,
                               com: np.ndarray, isotropic_translation: np.ndarray, use_eager:bool,
                               flip_axis: int=None, occupancy_radius:float=0.016) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Sample points with a focus on areas near the surface of the point cloud.
    For the uniform part, a grid sampling strategy is used.

    Args:
        mesh (py.Polydata): Input point cloud of shape (N, 3) normalized in [-1, 1].
        num_samples (int): Total number of samples to generate.
        surface_band (float): Standard deviation for noise added around surface points.
        probability_uniform (float): Fraction of samples drawn uniformly from the surface   .

    Returns:
        np.ndarray: Combined sample points of shape (num_samples, 3).
    """
    # Calculate the number of uniform and surface-focused samples
    num_surface_samples = int(num_samples * 0.25)  # 25%
    num_uniform_samples = int(num_samples * 0.5)  # 50%
    num_hard_off_surface_samples = num_samples - (num_surface_samples + num_uniform_samples)  # ~25%

    rng = np.random.default_rng(None)

    # 2) one-shot sampling of mesh indices for surface+off-surface
    total_mesh_pts = points.shape[0]
    all_idxs = rng.integers(0, total_mesh_pts, size=num_surface_samples + num_hard_off_surface_samples)
    surf_idxs = all_idxs[:num_surface_samples]
    off_idxs = all_idxs[num_surface_samples:]

    # 3) gather and jitter
    surface_samples = points[surf_idxs]
    off_surface_samples = points[off_idxs]
    off_surface_samples += rng.normal(loc=0.0,
                                            scale=surface_band, size=(num_hard_off_surface_samples, 3)
                                            )

    # 4) uniform in the [-1,1]^3 cube
    uniform_samples = rng.uniform(-1.0, 1.0, size=(num_uniform_samples, 3))

    samples = np.empty((num_samples, 3), dtype=points.dtype)
    samples[:num_surface_samples] = surface_samples
    samples[num_surface_samples: num_surface_samples + num_hard_off_surface_samples] = off_surface_samples
    samples[num_surface_samples + num_hard_off_surface_samples:] = uniform_samples

    eps = 1e-7

    # 4) self-check on a 10% random subset of surface_samples
    check_k = max(1, int(num_surface_samples * 0.1))
    check_idxs = rng.choice(num_surface_samples, check_k, replace=False)
    pts_to_check = surface_samples[check_idxs]

    # If flipping augmentation applied, we need to "inverse" it for computing the distances
    samples_copy = samples.copy()
    if flip_axis is not None:
        # Undo the flip augmentation
        pts_to_check[:, flip_axis] *= -1
        samples_copy[:, flip_axis] *= -1

    if use_eager:
        # We need to modify the segment endpoints since these are in the original coordinates, not rotated.
        P0 = ((np.copy(P0) - com) @ rotation_matrix + com + isotropic_translation)
        P1 = ((np.copy(P1) - com) @ rotation_matrix + com + isotropic_translation)
        # We also need to flip these segment endpoints. Now, the computation is done on the fly on the GPU.
        if flip_axis is not None:
            P0[:, flip_axis] *= -1
            P1[:, flip_axis] *= -1
        return samples, np.empty((num_samples), dtype=points.dtype), P0, P1, num_surface_samples

    assert np.all(
        point_to_graph_distance(pts=(pts_to_check - isotropic_translation - com) @ rotation_matrix.T + com, P0=P0,
                                P1=P1, tree_vert=kd_tree,
                                tree_seg=tree_segs)[0] < eps), f"Surface labels should be all ones."

    pseudo_thickness = occupancy_radius  # A fixed pseudo configurable thickness.
    # A little bit of extra perturbation might be helpful
    # NOTE: We remove the assert condition. Might need to be checked again later.
    samples_copy[:num_surface_samples] += rng.normal(loc=0.0, scale=0.005, size=(num_surface_samples, 3))
    samples_rot = (samples_copy - isotropic_translation - com) @ rotation_matrix.T + com  # Inverse PC
    dists, vec, _ = point_to_graph_distance(pts=samples_rot, P0=P0, P1=P1, tree_vert=kd_tree,
                                    tree_seg=tree_segs)
    labels = dists <= pseudo_thickness  # True => Surface points. False => Off surface points
    #assert np.all(labels[: num_surface_samples] == True), f"Surface labels should be all ones even with pseudo thickness."
    return samples, labels, P0, P1, num_surface_samples


def extract_surface(
                    prediction_field: np.ndarray,
                    threshold: float,
                    resolution: Tuple[float, float, float] = None) -> Tuple[np.ndarray, Union[np.ndarray, None], np.ndarray]:
    if resolution is None:
        l, h, w = prediction_field.shape[0: 3]
        dx, dy, dz = 1 / l, 1 / h, 1 / w
    else:
        dx, dy, dz = resolution
    if (prediction_field < 0).max() != 1 or (prediction_field < 0).min() != 0:
        print("Isosurface not found")
        return None, None, None
    verts, faces = mcubes.marching_cubes(prediction_field, 0)

    # 3) (Optional) center/translate verts
    # verts += np.array([-1, -1, -1])  # grid starts at -1

    verts_world = np.empty_like(verts)
    verts_world[:, 0] = verts[:, 0] * dx + -1
    verts_world[:, 1] = verts[:, 1] * dy + -1
    verts_world[:, 2] = verts[:, 2] * dz + -1

    # Convert faces to VTK format: prepend the count per face
    faces_with_counts = np.hstack([
        np.full((faces.shape[0], 1), 3, dtype=np.int64),
        faces.astype(np.int64)
    ])
    faces_flat = faces_with_counts.flatten()
    # The skeletonization operation
    binary_prediction = prediction_field > threshold
    skel = skeletonize(binary_prediction)
    skeleton_coords = np.argwhere(skel)
    skeleton_coords = skeleton_coords * np.array([dx, dy, dz])[None, :] + np.array([-1, -1, -1])[None, :]
    return verts_world, faces_flat, skeleton_coords


def extract_continuous_seeds(distance_field: np.ndarray,
                             threshold: float,
                             num_samples: int = 1000000,
                             grid_min: float = -1.0,
                             grid_max: float = 1.0) -> np.ndarray:
    """
    Extract approximate surface points from an inverted distance field by
    sampling in continuous space and thresholding interpolated values.

    Args:
        distance_field (np.ndarray): Discrete 3D array of inverted distance values, shape (R,R,R).
        threshold (float): Threshold in [0,1]; points with field > threshold are kept.
        num_samples (int): Number of random continuous samples to draw in the volume.
        grid_min (float): Minimum coordinate bound (default -1.0).
        grid_max (float): Maximum coordinate bound (default +1.0).

    Returns:
        np.ndarray: Seed points coordinates in continuous space, shape (P, 3).
    """
    R = distance_field.shape[0]
    # Define original grid coordinates
    xs = np.linspace(grid_min, grid_max, R)
    ys = np.linspace(grid_min, grid_max, R)
    zs = np.linspace(grid_min, grid_max, R)

    # Create interpolator for continuous trilinear interpolation
    interpolator = RegularGridInterpolator((xs, ys, zs),
                                           distance_field,
                                           method='linear',
                                           bounds_error=False,
                                           fill_value=0.0)

    # Sample random continuous points in the volume
    samples = np.random.uniform(grid_min, grid_max, size=(num_samples, 3))
    # Interpolate distance values
    values = interpolator(samples)

    # Threshold to select seeds
    seeds = samples[values > threshold]
    return seeds.astype(np.float32)


def compute_radius_from_grid_res(num_points_per_axis: int) -> float:
    # Since we operate between [-1, 1], the grid resolution is:
    grid_res = 2 / num_points_per_axis  # Assuming isotropic grid spacing
    return 1.1 * grid_res  # Slightly higher value


def find_bifurcation_and_terminals(graph):
    """
    Reads a VTP PolyData line‐graph, computes node degrees via PyG,
    and returns lists of (point_id, (x, y, z)) for:
      • Bifurcations: deg > 2
      • Terminals:    deg == 1
    """
    edge_index = torch.tensor(np.asarray(graph.lines.reshape(-1, 3)), dtype=torch.int64)[:, 1:].T  # shape [2, E]
    edge_index = torch_geometric.utils.to_undirected(edge_index)

    # 4) Compute node‐degree
    deg = degree(edge_index[0], num_nodes=graph.n_points, dtype=torch.long)

    # 5) Select bifurcations / terminals
    bif_ids = (deg > 2).nonzero(as_tuple=True)[0].tolist()
    term_ids = (deg == 1).nonzero(as_tuple=True)[0].tolist()

    # 6) Gather coordinates
    coords = torch.tensor(graph.points, dtype=torch.float)  # [N,3]
    bifurcations = np.stack([coords[i] for i in bif_ids])
    terminals = np.stack([coords[i] for i in term_ids])
    return np.concatenate([bifurcations, terminals])

from environment_setup import time_logging
@time_logging
def find_bifurcation(graph: pv.PolyData) -> torch.Tensor:
    """
    Reads a VTP PolyData line‐graph, computes node degrees via PyG,
    and returns the indices of nodes with
      • Bifurcations: deg > 2
    """
    edge_index = torch.tensor(np.asarray(graph.lines.reshape(-1, 3)), dtype=torch.int64)[:, 1:].T  # shape [2, E]
    edge_index = torch_geometric.utils.to_undirected(edge_index)

    # 4) Compute node‐degree
    deg = degree(edge_index[0], num_nodes=graph.n_points, dtype=torch.long)

    # 5) Select bifurcations / terminals
    bif_ids = (deg > 2).nonzero(as_tuple=True)[0]
    return bif_ids


def flip_augmentation(points: np.ndarray) -> Tuple[np.ndarray, Union[int, None]]:
    if np.random.uniform() < 0.5:  # 50% chance to flip
        # Randomly choose one axis index 0,1,2
        axis = np.random.choice([0, 1, 2])
        flipped = points.copy()
        flipped[:, axis] = -flipped[:, axis]
        return flipped, axis
    else:
        return points, None


def example_usage(sample_mesh):
    # --- Example Usage ---
    # Generate samples focusing on the road surface
    num_samples = 1000
    # sample_mesh.points, rot_matrix, com = rotate_point_cloud(sample_mesh.points)
    # Let us select a subset of points
    # Median value from the dataset is 4500.
    # points_locs = farthest_point_sample_non_batched(sample_mesh.points, 5000)
    # sample_mesh.points = sample_mesh.points[points_locs]
    # samples = surface_weighted_sampling(sample_mesh.points, num_samples, surface_band=0.05, probability_uniform=0.5)
    surface_band = 0.05
    isotropic_translation = np.zeros(3)
    P0, P1, segment_tree = get_segment_endpoints_and_kd_tree(mesh=sample_mesh)
    tree_verts = cKDTree(sample_mesh.points)
    # Apply the augmentation
    samples, occupancy, _, _, _ = surface_occupancy_sampling(points=sample_mesh.points, num_samples=num_samples,
                                                             kd_tree=cKDTree(sample_mesh.points),
                                                             surface_band=surface_band,
                                                             rotation_matrix=np.eye(3), com=np.zeros(3),
                                                             isotropic_translation=isotropic_translation,
                                                             P0=P0, P1=P1, tree_segs=segment_tree,
                                                             use_eager=False)

    # The plotting code for occupancy values
    # Plotting to visualize the difference
    fig = plt.figure(figsize=(14, 7))

    # Original point cloud (the road)
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(sample_mesh.points[:, 0], sample_mesh.points[:, 1], sample_mesh.points[:, 2], color='red',
                label='Points', s=5)
    ax1.set_title('Original Point Cloud')
    ax1.legend()
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)
    # Combined sampled points
    ax2 = fig.add_subplot(122, projection='3d')
    # Let us use slightly different alpha values for visualization
    # Create masks for each label
    mask0 = occupancy == 0
    mask1 = occupancy == 1
    vmin, vmax = occupancy.min(), occupancy.max()
    c0 = occupancy[mask0]
    c1 = occupancy[mask1]

    # The normal process
    samples0, samples1 = samples[mask0], samples[mask1]
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    scatter = ax2.scatter(samples0[:, 0], samples0[:, 1], samples0[:, 2], alpha=0.5 ** 3,
                          c=c0,
                          label='exterior points', s=5, norm=norm, cmap='viridis')
    scatter = ax2.scatter(samples1[:, 0], samples1[:, 1], samples1[:, 2], alpha=1.0,
                          label='surface points', c=c1,
                          s=5, norm=norm, cmap='viridis')
    ax2.set_title('Surface Weighted Samples')
    cbar = plt.colorbar(scatter, pad=0.1)
    cbar.set_label('Occupancy Value')
    ax2.legend()
    plt.show()



if __name__ == "__main__":
    all_centerlines_folder_loc = "/mnt/elephant/chinmay/centerlines_dataset/atm_and_topcow/"
    sample = "ATM_049_0000_graph.vtp"
    sample_path = os.path.join(all_centerlines_folder_loc, sample)
    sample_mesh = load_scaled_vtp(sample_path)
    # save_vtp(sample_mesh, os.getcwd(), sample_path)
    example_usage(sample_mesh)
    # threhold_check(sample_mesh)
    # peak_finding_algo_check(sample_mesh)
    # peak_finding_algo_check(sample_mesh)
