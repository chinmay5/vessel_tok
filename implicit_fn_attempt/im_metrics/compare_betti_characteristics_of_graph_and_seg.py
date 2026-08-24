from __future__ import annotations

import glob
import os
from typing import Tuple, Optional, Dict, Any, List
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import networkx as nx
import nibabel as nib
import pyvista as pv
from tqdm import tqdm
from skimage.measure import euler_number, label


# -------------------------
# Betti from segmentation
# -------------------------
def betti_number(img: np.ndarray) -> Tuple[int, int]:
    """Return (b0, b1) for a 3D binary image."""
    img = np.asarray(img)
    img = np.squeeze(img)
    assert img.ndim == 3, f"Expected 3D after squeeze, got {img.shape}"

    # pad
    padded = np.pad(img, pad_width=1, mode="constant", constant_values=0)
    unique_vals = np.unique(padded)
    assert set(unique_vals).issubset({0, 1}), f"Expected binary image, got {unique_vals[:10]}"

    N6 = 1
    N26 = 3

    _, b0 = label(padded, return_num=True, connectivity=N26)
    euler_char_num = euler_number(padded, connectivity=N26)
    _, b2 = label(1 - padded, return_num=True, connectivity=N6)
    b2 -= 1

    b1 = b0 + b2 - euler_char_num
    return int(b0), int(b1)


def load_and_binarize_nii(path: str, thr: float = 0.5) -> np.ndarray:
    """Load NIfTI and binarize without forcing float64 get_fdata()."""
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj)
    arr = np.squeeze(arr)
    return (arr > thr).astype(np.uint8)


# -------------------------
# Betti from graphs
# -------------------------
def compute_betti_characteristics(G: nx.Graph) -> Tuple[int, int]:
    """For undirected graph: b0 = #components, b1 = E - V + b0."""
    # If you ever pass a DiGraph, convert to undirected:
    if G.is_directed():
        G = G.to_undirected()
    b0 = nx.number_connected_components(G)
    b1 = G.number_of_edges() - G.number_of_nodes() + b0
    return int(b0), int(b1)


def load_vtp_simple(graph_filename: str, directed: bool = False) -> nx.Graph:
    """
    For segment-style VTPs where vtk_data.lines is strictly [2,u,v, 2,u,v, ...]
    so reshape(-1,3) is valid.
    """
    vtk_data = pv.read(graph_filename)
    pos = np.asarray(vtk_data.points, dtype=np.float32)

    lines = np.asarray(vtk_data.lines, dtype=np.int64)
    if lines.size % 3 != 0:
        raise ValueError(f"{graph_filename}: lines array not divisible by 3; not segment-style VTP.")

    lines = lines.reshape(-1, 3)
    # Expect first column == 2 for all rows
    # (If not, this file actually stores polylines; you need the vmtk parser.)
    if not np.all(lines[:, 0] == 2):
        raise ValueError(f"{graph_filename}: not pure segments (found counts != 2).")

    edges = lines[:, 1:]  # (E,2)

    G = nx.DiGraph() if directed else nx.Graph()
    for i, p in enumerate(pos):
        G.add_node(int(i), pos=p)
    G.add_edges_from((int(u), int(v)) for u, v in edges)
    return G


def load_vmtk_graph(vtp_file: str, directed: bool = False, do_clean: bool = False) -> nx.Graph:
    """
    Generic polyline parser for VMTK-like centerline networks.
    NOTE: cleaning can merge points and reduce edges; default is False.
    """
    vtk_data = pv.read(vtp_file).clean()
    pos = np.asarray(vtk_data.points, dtype=np.float32)
    lines = np.asarray(vtk_data.lines, dtype=np.int64)

    polylines = []
    i = 0
    while i < lines.size:
        n = int(lines[i])
        ids = lines[i + 1:i + 1 + n].astype(np.int64)
        polylines.append(ids)
        i += n + 1

    # print("n_cells:", vtk_data.n_cells, "parsed:", len(polylines))
    # print("first polyline length:", len(polylines[0]), "point ids:", polylines[0][:10])

    # Build edge list from consecutive pairs in each polyline
    edge_chunks = []
    for ids in polylines:
        if len(ids) >= 2:
            edge_chunks.append(np.column_stack([ids[:-1], ids[1:]]))

    edges = np.vstack(edge_chunks) if edge_chunks else np.empty((0, 2), dtype=np.int64)

    # Force undirected uniqueness if requested / needed
    # (Avoid torch_geometric for speed + multiprocessing stability)
    if not directed:
        if edges.size > 0:
            u = np.minimum(edges[:, 0], edges[:, 1])
            v = np.maximum(edges[:, 0], edges[:, 1])
            edges = np.unique(np.column_stack([u, v]), axis=0)

    G = nx.DiGraph() if directed else nx.Graph()
    for i, p in enumerate(pos):
        G.add_node(int(i), pos=p)
    G.add_edges_from((int(u), int(v)) for u, v in edges)
    return G


# -------------------------
# Parallel worker
# -------------------------
def _process_one(
    vtp_file: str,
    seg_folder_loc: str,
    all_centerline_loc: str,
    thr: float = 0.5,
) -> Optional[Dict[str, Any]]:
    """
    For one VMTK network vtp:
      - load VMTK graph -> betti
      - load Voreen centerline -> betti
      - load corresponding segmentation nii.gz -> betti
    """
    # VMTK graph
    G_vmtk = load_vmtk_graph(vtp_file, directed=False, do_clean=False)
    b0_vmtk, b1_vmtk = compute_betti_characteristics(G_vmtk)

    # Matching filenames
    base_filename = os.path.basename(vtp_file).replace("-network.vtp", ".vtp")

    # Voreen graph
    voreen_centerline_file = os.path.join(all_centerline_loc, base_filename)
    if not os.path.exists(voreen_centerline_file):
        return None
    G_voreen = load_vtp_simple(voreen_centerline_file, directed=False)
    b0_voreen, b1_voreen = compute_betti_characteristics(G_voreen)

    # Segmentation
    seg_path = os.path.join(seg_folder_loc, base_filename.replace(".vtp", ".nii.gz"))
    if not os.path.exists(seg_path):
        return None
    seg = load_and_binarize_nii(seg_path, thr=thr)
    b0_seg, b1_seg = betti_number(seg)

    return {
        "filename": base_filename,
        "b0_seg": b0_seg,
        "b1_seg": b1_seg,
        "b0_vmtk": b0_vmtk,
        "b1_vmtk": b1_vmtk,
        "b0_voreen": b0_voreen,
        "b1_voreen": b1_voreen,
    }


def main():
    folder_loc = "/mnt/dog/chinmay/temp/gt_and_recons_for_vmtk/"
    seg_folder_loc = "/mnt/dog/chinmay/temp/gt_and_recons_for_vmtk/ground_truth_samples"
    all_centerline_loc = "/mnt/elephant/chinmay/centerlines_dataset/all_centerlines"
    all_vtp_files = sorted(glob.glob(os.path.join(folder_loc, "ground_truth_vmtk", "*.vtp")))

    if not all_vtp_files:
        raise FileNotFoundError("No VTP files found.")

    # Avoid oversubscription from native libs
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    max_workers = min(os.cpu_count() or 1, 32)
    thr = 0.5

    results: List[Dict[str, Any]] = []
    skipped = 0

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [
            ex.submit(_process_one, vtp, seg_folder_loc, all_centerline_loc, thr)
            for vtp in all_vtp_files
        ]

        for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing (parallel)"):
            out = fut.result()
            if out is None:
                skipped += 1
            else:
                results.append(out)

    if not results:
        raise RuntimeError("No results produced (missing matching files?)")

    b0_seg = np.array([r["b0_seg"] for r in results], dtype=np.float64)
    b1_seg = np.array([r["b1_seg"] for r in results], dtype=np.float64)
    b0_vmtk = np.array([r["b0_vmtk"] for r in results], dtype=np.float64)
    b1_vmtk = np.array([r["b1_vmtk"] for r in results], dtype=np.float64)
    b0_voreen = np.array([r["b0_voreen"] for r in results], dtype=np.float64)
    b1_voreen = np.array([r["b1_voreen"] for r in results], dtype=np.float64)

    print("\nSegmentation Betti numbers:")
    print(f"Mean B0: {b0_seg.mean():.4f}, Mean B1: {b1_seg.mean():.4f}")

    print("\nVMTK Graph Betti numbers:")
    print(f"Mean B0: {b0_vmtk.mean():.4f}, Mean B1: {b1_vmtk.mean():.4f}")

    print("\nVoreen Graph Betti numbers:")
    print(f"Mean B0: {b0_voreen.mean():.4f}, Mean B1: {b1_voreen.mean():.4f}")

    if skipped > 0:
        print(f"\nWARNING: Skipped {skipped} cases due to missing voreen/seg files.")

    # Optional per-file print (serial, after aggregation)
    # for r in results:
    #     print(f"{r['filename']}: VMTK (B0={r['b0_vmtk']}, B1={r['b1_vmtk']}), "
    #           f"Voreen (B0={r['b0_voreen']}, B1={r['b1_voreen']}), "
    #           f"Seg (B0={r['b0_seg']}, B1={r['b1_seg']})")


if __name__ == "__main__":
    main()
