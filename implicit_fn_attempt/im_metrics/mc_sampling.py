#!/usr/bin/env python3
"""
We use the script to precompute the query points. This is obtained from the sdf_gen library.
Starter script for generating SDF samples from a .vtp mesh.

Follows the steps in https://github.com/1zb/sdf_gen README:
- load mesh
- normalize (box normalization, [-1, 1])
- sample surface, volume, and near-surface points
- compute SDF on GPU with mesh2sdf2_cuda
- save NPZ with shifts/scale and point+SDF arrays

Requirements (see README):
  - PyTorch w/ CUDA 12.4
  - cuda-nvcc 12.4 (to build the extension)
  - Build: cd mesh2sdf2_cuda && python setup.py install
  - pip: point_cloud_utils, trimesh, pyvista
"""

import os
import glob
from typing import Tuple

import numpy as np
import torch
import point_cloud_utils as pcu
import pyvista as pv
from tqdm import tqdm
import mesh2sdf
import multiprocessing as mp

from environment_setup import PROJECT_ROOT_DIR, load_config

# --- PLACEHOLDERS: set these to your files ---
INPUT_MESH_VTP = "/mnt/elephant/chinmay/centerlines_dataset/mc_fixed_volume_graphs/occupancy/resolution_256/graph_data/ATM2022_ATM_510_0000_graph.vtp"     # <--- replace me
OUTPUT_NPZ     = "/mnt/elephant/chinmay/centerlines_dataset/mc_fixed_volume_graphs/occupancy/resolution_256/sampled_points/ATM2022_ATM_510_0000_graph.npz"    # <--- replace me

# Sampling sizes (match README defaults)
N_VOL  = 50000 #500000
N_NEAR = 50000 #500000

def polydata_to_triangles(pd: pv.PolyData):
    """Return (v, f) with triangles-only faces from a PyVista PolyData."""
    if not isinstance(pd, pv.PolyData):
        raise TypeError("Expected a pyvista.PolyData")

    # Ensure triangles
    tri = pd.triangulate()

    v = np.asarray(tri.points, dtype=np.float64)  # (N, 3)

    # VTK face array layout: [n, i, j, k,  n, i, j, k, ...]
    faces = tri.faces.reshape(-1, 4)
    if not np.all(faces[:, 0] == 3):
        raise ValueError("Non-triangle faces encountered after triangulate().")

    f = faces[:, 1:4].astype(np.int64)  # (M, 3)
    return v, f

# def box_normalize(v: np.ndarray):
#     """Box normalization to [-1, 1] with 0.99 safetymargin (as in README)."""
#     shifts = (v.max(axis=0) + v.min(axis=0)) / 2.0
#     v_centered = v - shifts
#     scale = (1.0 / np.abs(v_centered).max()) * 0.99
#     v_norm = v_centered * scale
#     return v_norm, shifts.astype(np.float32), float(scale)


def make_vertex_polydata(points: np.ndarray):
    """
    Create a PyVista PolyData containing only vertex cells for each point.
    This ensures ParaView displays them as a proper point cloud.
    """
    n = points.shape[0]
    pd = pv.PolyData(points)
    # build [1, 0, 1, 1, 1, 2, ...] layout for VTK verts
    verts = np.c_[np.ones(n, dtype=np.int64), np.arange(n, dtype=np.int64)].ravel()
    pd.verts = verts
    return pd

def denormalize(x_norm: np.ndarray, shifts: np.ndarray, scale: float) -> np.ndarray:
    """x_world = x_norm / scale + shifts"""
    return (x_norm.astype(np.float32) / float(scale)) + shifts.astype(np.float32)

def sanity_check_npz(npz_path: str, output_dir: str):
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"Could not find NPZ: {npz_path}")
    os.makedirs(output_dir, exist_ok=True)

    npz = np.load(npz_path)
    # Required fields from the starter script
    shifts = npz["shifts"]          # (3,)
    scale  = float(npz["scale"])    # scalar

    # Optional arrays (depending on how you saved)
    vol_points   = npz["vol_points"]        # (N,3)
    vol_sdf      = npz["vol_sdf"]           # (N,)
    near_points  = npz["near_points"]       # (M,3)
    near_sdf     = npz["near_sdf"]          # (M,)
    surface_pts  = npz.get("surface_points", None)  # (K,3) optional

    # Denormalize all to original mesh coordinates
    vol_world  = denormalize(vol_points,  shifts, scale)
    near_world = denormalize(near_points, shifts, scale)
    surf_world = denormalize(surface_pts, shifts, scale) if surface_pts is not None else None

    # --- Write separate point clouds ---
    # Volume
    pd_vol = make_vertex_polydata(vol_world)
    pd_vol["sdf"] = vol_sdf.astype(np.float32)
    pd_vol.save(os.path.join(output_dir, "points_volume.vtp"))

    # Near-surface
    pd_near = make_vertex_polydata(near_world)
    pd_near["sdf"] = near_sdf.astype(np.float32)
    pd_near.save(os.path.join(output_dir, "points_near.vtp"))

    # Surface (no SDF)
    if surf_world is not None:
        pd_surf = make_vertex_polydata(surf_world)
        pd_surf.save(os.path.join(output_dir, "points_surface.vtp"))

    # --- Combined file (with set_id to distinguish groups) ---
    # set_id: 0=volume, 1=near, 2=surface
    parts = [vol_world, near_world]
    ids   = [np.zeros(len(vol_world), dtype=np.int32),
             np.ones(len(near_world), dtype=np.int32)]
    sdfs  = [vol_sdf.astype(np.float32), near_sdf.astype(np.float32)]

    if surf_world is not None:
        parts.append(surf_world)
        ids.append(np.full(len(surf_world), 2, dtype=np.int32))

    all_pts = np.concatenate(parts, axis=0)
    all_ids = np.concatenate(ids, axis=0)

    pd_all = make_vertex_polydata(all_pts)
    pd_all["set_id"] = all_ids

    # SDF array aligned to points that have it; pad with NaN for surface-only points
    if surf_world is not None:
        sdf_all = np.concatenate([sdfs[0], sdfs[1], np.full(len(surf_world), np.nan, dtype=np.float32)])
    else:
        sdf_all = np.concatenate([sdfs[0], sdfs[1]])
    pd_all["sdf"] = sdf_all

    pd_all.save(os.path.join(output_dir, "points_all.vtp"))

    print("Saved:")
    print(" - points_volume.vtp (with 'sdf')")
    print(" - points_near.vtp   (with 'sdf')")
    if surf_world is not None:
        print(" - points_surface.vtp (no 'sdf')")
    print(" - points_all.vtp     (with 'sdf' and 'set_id')")


def process_single_mesh(input_vtp_path, output_npz_path, min_perturb, max_perturb):
    """Process a single VTP mesh file and generate SDF samples."""
    if not os.path.isfile(input_vtp_path):
        raise FileNotFoundError(f"Input not found: {input_vtp_path}")

    mesh_pd = pv.read(input_vtp_path)
    v, f = polydata_to_triangles(mesh_pd)  # v: (N,3), f: (M,3)

    # We assume that the input mesh is already watertight and manifold.
    # It is normalized as well.
    # --- Normalize (box) ---
    # v_norm, shifts, scale = box_normalize(v)

    v_norm = v
    shifts = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    scale = 1.0

    # --- Surface sampling (sample positions on the triangulated surface) ---
    # README uses point_cloud_utils for sampling + barycentric interpolation
    # Here, we sample N_NEAR surface points to jitter later for near-surface.
    fid, bc = pcu.sample_mesh_random(v_norm.astype(np.float32), f.astype(np.int32), N_NEAR)
    surface_points = pcu.interpolate_barycentric_coords(f, fid, bc, v_norm).astype(np.float32)  # (N_NEAR, 3)

    # --- Volume sampling ---
    # Box normalization -> uniform in [-1, 1]^3
    vol_points = (np.random.rand(N_VOL, 3).astype(np.float32) * 2.0) - 1.0  # (N_VOL, 3)

    # --- Near-surface sampling (two noise scales, then concat) ---
    # We need to randomly select a subset of surface points to jitter
    idx = np.random.choice(surface_points.shape[0], size=N_NEAR//2, replace=False)
    surface_points_subset = surface_points[idx]
    near_points_small = surface_points_subset + np.random.normal(scale=min_perturb, size=(N_NEAR//2, 3)).astype(np.float32)
    near_points_large = surface_points_subset + np.random.normal(scale=max_perturb,  size=(N_NEAR//2, 3)).astype(np.float32)
    near_points = np.concatenate([near_points_small, near_points_large], axis=0).astype(np.float32)  # (N_NEAR, 3)

    # --- SDF computation on GPU (mesh2sdf2_cuda) ---
    # Transfer mesh (v_norm,f) to torch, build triangle soup [Vtx indexed by faces]
    v_t = torch.from_numpy(v_norm).float().cuda(non_blocking=True)
    f_t = torch.from_numpy(f).long().cuda(non_blocking=True)
    mesh_triangles = v_t[f_t]  # (M, 3, 3) float32 on CUDA

    # Volume SDF
    vol_points_t = torch.from_numpy(vol_points).float().cuda(non_blocking=True)
    vol_sdf = mesh2sdf.mesh2sdf_gpu(vol_points_t, mesh_triangles)[0].detach().cpu().numpy().astype(np.float32)

    # Near-surface SDF
    near_points_t = torch.from_numpy(near_points).float().cuda(non_blocking=True)
    near_sdf = mesh2sdf.mesh2sdf_gpu(near_points_t, mesh_triangles)[0].detach().cpu().numpy().astype(np.float32)

    # --- Save NPZ (matching keys from the README) ---
    os.makedirs(os.path.dirname(output_npz_path) or ".", exist_ok=True)
    np.savez(
        output_npz_path,
        shifts=shifts,                     # (3,)
        scale=np.float32(scale),           # scalar
        vol_points=vol_points,             # (N_VOL, 3)
        vol_sdf=vol_sdf,                   # (N_VOL,)
        near_points=near_points,           # (2*N_NEAR, 3)
        near_sdf=near_sdf,                 # (2*N_NEAR,)
        surface_points=surface_points,     # (N_NEAR, 3)
    )

    print(f"Saved: {output_npz_path}")
    print("Fields: shifts, scale, vol_points, vol_sdf, near_points, near_sdf, surface_points")

def process_single_mesh_wrapper(args):
    """Wrapper for multiprocessing to handle exceptions."""
    input_vtp_path, output_npz_path, min_perturb, max_perturb = args
    try:
        process_single_mesh(input_vtp_path, output_npz_path, min_perturb=min_perturb, max_perturb=max_perturb)
        return f"Processed: {input_vtp_path}"
    except Exception as e:
        return f"Error processing {input_vtp_path}: {e}"

def process_folder(input_folder, output_folder, min_perturb, max_perturb, num_processes=16):
    """Process all VTP files in the input folder and save NPZ files to output folder using multiprocessing."""
    if not os.path.isdir(input_folder):
        raise FileNotFoundError(f"Input folder not found: {input_folder}")
    
    os.makedirs(output_folder, exist_ok=True)
    
    # Find all VTP files in the input folder
    vtp_pattern = os.path.join(input_folder, "*.vtp")
    vtp_files = glob.glob(vtp_pattern)
    
    if not vtp_files:
        print(f"No VTP files found in {input_folder}")
        return
    
    print(f"Found {len(vtp_files)} VTP files to process")
    
    # Prepare list of (input_vtp_path, output_npz_path) tuples
    tasks = []
    for vtp_file in vtp_files:
        basename = os.path.splitext(os.path.basename(vtp_file))[0]
        output_npz = os.path.join(output_folder, f"{basename}.npz")
        tasks.append((vtp_file, output_npz, min_perturb, max_perturb))
    
    # Use multiprocessing pool
    #with mp.Pool(processes=num_processes) as pool:
    #    results = pool.map(process_single_mesh_wrapper, tasks)
    
    # Print results
    #for result in results:
    #    print(result)

    # Minimal change to give expected time
    # Use multiprocessing pool with streaming results + tqdm ETA
    with mp.Pool(processes=num_processes) as pool:                               # CHANGED
        results = []                                                             # NEW
        with tqdm(total=len(tasks), desc="Processing meshes",                    # NEW
                  unit="mesh", smoothing=0.2) as pbar:                           # NEW
            for res in pool.imap_unordered(process_single_mesh_wrapper,          # NEW
                                           tasks, chunksize=1):                  # NEW
                results.append(res)                                              # NEW
                pbar.update(1)                                                   # NEW

    # Print results (unchanged behavior, now after progress completes)
    for result in results:                                                       # NEW
        print(result)

def main():
    # --- Process single file (original behavior) ---
    # process_single_mesh(INPUT_MESH_VTP, OUTPUT_NPZ, min_perturb=0.005, max_perturb=0.05)
    
    # --- Sanity check: load NPZ, denormalize points, save VTPs ---
    # sanity_check_npz(OUTPUT_NPZ, "sanity_check_sdf_output")

    # --- Uncomment to process all VTP files in a folder ---
    import os
    # export OMP_NUM_THREADS=4
    # export MKL_NUM_THREADS=4
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    # Nopt using 0.016 since that is the default we used earlier
    # occupancy_radius_values = [0.006, 0.008, 0.032, 0.064]  # 0.006
    # min_epsilon_perturbation_values = [0.001, 0.002, 0.005, 0.005] # 0.001
    # max_epsilon_perturbation_values = [0.01, 0.02, 0.05, 0.05] # 0.01
    # cfg = load_config()
    # mesh_base_path = cfg.setup.MC_MESH_PATH  # /mnt/elephant/chinmay/centerlines_dataset/mc_fixed_volume_graphs
    # for occupancy_radius, min_perturb, max_perturb in zip(occupancy_radius_values, min_epsilon_perturbation_values, max_epsilon_perturbation_values):
    #     input_folder = f"{mesh_base_path}/occupancy/resolution_256/_occ_radius_{occupancy_radius}/graph_data"
    #     output_folder = f"{mesh_base_path}/occupancy/resolution_256/_occ_radius_{occupancy_radius}/sampled_points"
    #     process_folder(input_folder, output_folder, min_perturb=min_perturb, max_perturb=max_perturb, num_processes=4)
    # For radius 0.016, we use this default value
    # We load the renderings of the OOD samples.

    # Creating utility functions for the OOD renderings
    def get_gt_renderings_dir(dataset_name) -> Tuple[str, str]:
        assert dataset_name in ["atm", "topcow", "costa", "kidney"], f"Unknown dataset name: {dataset_name}"
        if dataset_name in ["atm", "topcow", "costa"]:
            dataset_folder = os.path.join(PROJECT_ROOT_DIR, "ood_checks", dataset_name, "rendering")
            output_folder = dataset_folder.replace("rendering", "sdf_values")
        else:
            dataset_folder = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/renderings"
            output_folder = dataset_folder.replace("renderings", "sdf_values")
        return dataset_folder, output_folder

    dataset_type = ["kidney"] #["atm", "topcow", "costa", "kidney"]
    for dataset in dataset_type:
        input_folder, output_folder = get_gt_renderings_dir(dataset)
        os.makedirs(output_folder, exist_ok=True)
        process_folder(input_folder, output_folder, min_perturb=0.005, max_perturb=0.05, num_processes=4)
    # input_folder = "/mnt/elephant/chinmay/centerlines_dataset/mc_fixed_volume_graphs/occupancy/resolution_256/graph_data"
    # output_folder = "/mnt/elephant/chinmay/centerlines_dataset/mc_fixed_volume_graphs/occupancy/resolution_256/sampled_points"
    # process_folder(input_folder, output_folder, num_processes=4)

if __name__ == "__main__":
    main()
