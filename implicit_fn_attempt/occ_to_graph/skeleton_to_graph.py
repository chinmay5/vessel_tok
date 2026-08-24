import glob
import os
import random
import sys

import nibabel
import numpy as np
import networkx as nx
import pyvista as pv
from typing import Tuple, List, Dict

from scipy.ndimage import binary_fill_holes, generate_binary_structure, binary_closing
from skimage.morphology import skeletonize
from tqdm import tqdm

from environment_setup import PROJECT_ROOT_DIR, load_config
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp, load_unscaled_vtp
from utils.file_utils import save_pickle


def _neighbor_offsets() -> np.ndarray:
    """Return integer neighbor offsets for 26-connectivity in voxel grid."""
    offs = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if i == j == k == 0:
                    continue
                offs.append((i, j, k))
    return np.asarray(offs, dtype=int)


def _step_len(dxi: int, dyi: int, dzi: int, spacing: Tuple[float, float, float]) -> float:
    """Physical step length for a neighbor offset given spacing."""
    dx, dy, dz = spacing
    return float(np.linalg.norm([dxi * dx, dyi * dy, dzi * dz]))


def _triangle_candidates_discrete(
        Gvox: nx.Graph,
        only_near_junctions: bool
) -> List[Tuple[int, int, int, int]]:
    """
    Enumerate tiny-triangle edges to consider removing, using Manhattan priority.
    Returns tuples (a, b, manhattan, tie_break_score). Edges with larger 'manhattan'
    are more diagonal and are removed first (subject to connectivity).
    """
    deg = dict(Gvox.degree())
    cand = set()  # store as sorted edge tuples

    for u, v, _ in Gvox.edges(data=True):
        if only_near_junctions and (deg[u] < 3 and deg[v] < 3):
            continue
        commons = set(Gvox.neighbors(u)).intersection(Gvox.neighbors(v))
        for w in commons:
            if only_near_junctions and (deg[w] < 3 and deg[u] < 3 and deg[v] < 3):
                continue
            try:
                m_uv = Gvox[u][v]["manhattan"]
                m_uw = Gvox[u][w]["manhattan"]
                m_vw = Gvox[v][w]["manhattan"]
            except KeyError:
                continue
            max_m = max(m_uv, m_uw, m_vw)
            if m_uv == max_m:
                cand.add(tuple(sorted((u, v))))
            elif m_uw == max_m:
                cand.add(tuple(sorted((u, w))))
            elif m_vw == max_m:
                cand.add(tuple(sorted((v, w))))
            else:
                raise ValueError("Unexpected condition in triangle candidate selection.")

    out = []
    for a, b in cand:
        m = Gvox[a][b]["manhattan"]
        tb = (max(deg[a], deg[b]), deg[a] + deg[b])
        out.append((a, b, m, tb))
    out.sort(key=lambda t: (t[2], t[3][0], t[3][1]), reverse=True)
    return out


def _prune_tiny_triangles_discrete_preserving(
        Gvox: nx.Graph,
        only_near_junctions: bool = True,
        preserve_connectivity: bool = True,
        max_iters: int = 5,
) -> None:
    """
    Remove 'most-diagonal' edges that close 3-cycles, skipping bridges to preserve connectivity.
    Iterate a few rounds to a fixed point.
    """
    if Gvox.number_of_edges() == 0:
        return

    for _ in range(max_iters):
        cands = _triangle_candidates_discrete(Gvox, only_near_junctions)
        if not cands:
            break

        removed_any = False
        for a, b, _, _ in cands:
            if not Gvox.has_edge(a, b):
                continue
            if preserve_connectivity:
                edge_data = Gvox[a][b].copy()
                Gvox.remove_edge(a, b)
                if not nx.is_connected(Gvox):
                    Gvox.add_edge(a, b, **edge_data)
                    continue
                removed_any = True
            else:
                Gvox.remove_edge(a, b)
                removed_any = True
        if not removed_any:
            break


# --- Topology-preserving smoothing for geometry (positions only, in voxel space) ---

def taubin_smooth_graph_positions(
        G: nx.Graph,
        iterations: int = 12,
        lam: float = 0.5,
        mu: float = -0.53,
        restrict_to_deg2: bool = True,
) -> None:
    """
    Taubin smoothing on node 'pos' to reduce voxel jaggies without shrinking.
    - Keeps endpoints (deg=1) and junctions (deg>=3) fixed when restrict_to_deg2=True.
    - Recomputes edge 'length' after smoothing.
    Positions and lengths are all in voxel units.
    """
    if G.number_of_nodes() == 0:
        return

    P: Dict[int, np.ndarray] = {n: np.array(G.nodes[n]['pos'], dtype=np.float64) for n in G.nodes}
    deg = dict(G.degree())
    fixed = {n for n, k in deg.items() if k != 2} if restrict_to_deg2 else set()

    def laplacian_delta(pos_dict: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        d = {}
        for n in G.nodes:
            if n in fixed:
                continue
            nbrs = list(G.neighbors(n))
            if not nbrs:
                continue
            avg = np.mean([pos_dict[m] for m in nbrs], axis=0)
            d[n] = avg - pos_dict[n]
        return d

    for _ in range(iterations):
        d1 = laplacian_delta(P)
        for n, dv in d1.items():
            P[n] = P[n] + lam * dv
        d2 = laplacian_delta(P)
        for n, dv in d2.items():
            P[n] = P[n] + mu * dv

    for n, p in P.items():
        G.nodes[n]['pos'] = (float(p[0]), float(p[1]), float(p[2]))

    for u, v, data in G.edges(data=True):
        pu, pv = np.array(G.nodes[u]['pos']), np.array(G.nodes[v]['pos'])
        data['length'] = float(np.linalg.norm(pv - pu))  # voxel-space length


def remove_small_components(G: nx.Graph, min_nodes: int = 5) -> None:
    """
    Remove connected components that have fewer than min_nodes nodes.
    Modifies the graph in-place.
    
    Args:
        G: NetworkX graph to clean
        min_nodes: Minimum number of nodes a component must have to be kept
    """
    if G.number_of_nodes() == 0:
        return
    
    # Find all connected components
    components = list(nx.connected_components(G))
    
    # Identify small components to remove
    nodes_to_remove = []
    removed_count = 0
    for component in components:
        if len(component) < min_nodes:
            nodes_to_remove.extend(component)
            removed_count += 1
    
    # Remove the nodes (and their edges)
    G.remove_nodes_from(nodes_to_remove)
    
    if removed_count > 0:
        print(f"Removed {removed_count} small components with total {len(nodes_to_remove)} nodes")



def our_cleaning_style(Gvox, max_cycle_length: int = 10):
    """
    Remove largest edge in cycles of length 3 to max_cycle_length.
    Safely handles cases where edges may have been removed in previous iterations.
    """

    def remove_largest_edge_in_cycle(cycle_nodes):
        """
        Remove the edge with maximum weight in a cycle.
        Returns True if an edge was removed, False otherwise.
        """
        n = len(cycle_nodes)
        # Build edge pairs: (node[i], node[i+1]) wrapping around
        edge_pairs = [(cycle_nodes[i], cycle_nodes[(i + 1) % n]) for i in range(n)]

        edges = []
        for a, b in edge_pairs:
            if Gvox.has_edge(a, b):
                data = Gvox.get_edge_data(a, b)
                if data is not None and 'w' in data:
                    edges.append((a, b, data['w']))

        # Only proceed if all edges in the cycle still exist
        if len(edges) != len(edge_pairs):
            return False

        # Find and remove the edge with maximum weight
        a, b, _ = max(edges, key=lambda x: x[2])
        if Gvox.has_edge(a, b):
            Gvox.remove_edge(a, b)
            return True
        return False

    # Process cycles from length 3 to max_cycle_length
    for cycle_len in range(3, max_cycle_length + 1):
        cycles = [c for c in nx.cycle_basis(Gvox) if len(c) == cycle_len]
        removed_count = 0
        for cycle in cycles:
            if remove_largest_edge_in_cycle(cycle):
                removed_count += 1

        if removed_count > 0:
            print(f"Removed {removed_count} edges from cycles of length {cycle_len}")

    # Let us also remove the small components that may have formed
    remove_small_components(Gvox, min_nodes=10)  # Adjust min_nodes as needed

def build_graph_from_occ_file(
        skeleton_points: np.ndarray,  # (N,3) voxel-space points (float or int)
        clean_graph: bool = False,
        origin=(0.0, 0.0, 0.0),  # still allowed; in voxel units
        smooth_coords: bool = True,
        smooth_iters: int = 12,
        smooth_lambda: float = 0.5,
        smooth_mu: float = -0.53,
        smooth_only_deg2: bool = True,
):
    """
    Build a graph directly in native voxel space (unit spacing).
    Node 'pos' is in voxel units; edge 'length' is Euclidean in voxel units.
    """
    spacing = (1.0, 1.0, 1.0)  # native voxel grid
    x0, y0, z0 = origin

    if skeleton_points.size == 0:
        print("No skeleton points")
        return nx.Graph(), {}

    # Snap to voxel centers and deduplicate (assumes points are near integer voxels)
    pts_xyz = skeleton_points.astype(np.float64)  # (N,3) xyz in voxel units
    idx_xyz = np.rint(pts_xyz).astype(np.int64)

    seen, sk_idx = set(), []
    for t in map(tuple, idx_xyz):
        if t not in seen:
            seen.add(t)
            sk_idx.append(t)
    sk_idx = np.asarray(sk_idx, dtype=np.int64)
    if sk_idx.size == 0:
        return nx.Graph(), {}

    # 2) Build 26-connected voxel graph
    offs = _neighbor_offsets()
    Gvox = nx.Graph()
    idx_map = {tuple(c): i for i, c in enumerate(sk_idx)}
    for i, c in enumerate(sk_idx):
        Gvox.add_node(i, coord=tuple(map(int, c)))  # integer (x,y,z)

    for i, (x, y, z) in enumerate(sk_idx):
        for dxi, dyi, dzi in offs:
            nb = (int(x + dxi), int(y + dyi), int(z + dzi))
            j = idx_map.get(nb)
            if j is not None and i < j:
                Gvox.add_edge(
                    i, j,
                    w=_step_len(dxi, dyi, dzi, spacing),
                    manhattan=abs(dxi) + abs(dyi) + abs(dzi)
                )

    if Gvox.number_of_edges() == 0:
        return nx.Graph(), {}

    # 3) Tiny triangle pruning (topology-safe)
    if clean_graph:
        # _prune_tiny_triangles_discrete_preserving(Gvox, only_near_junctions=True)
        our_cleaning_style(Gvox, max_cycle_length=10)  # Cleaning tiny cycles and islands coming as artifacts.

    # 4A) No compression: keep every neighbor edge
    G = nx.Graph()
    G.graph["origin_xyz_vox"] = origin  # voxel-units origin
    for nid, data in Gvox.nodes(data=True):
        x, y, z = data['coord']
        G.add_node(
            nid,
            pos=(x + x0, y + y0, z + z0),  # voxel coords (+ origin if used)
            voxel=(int(x), int(y), int(z))
        )
    for u, v, _ in Gvox.edges(data=True):
        cu = np.array(Gvox.nodes[u]['coord'], dtype=float)
        cv = np.array(Gvox.nodes[v]['coord'], dtype=float)
        L = float(np.linalg.norm(cv - cu))  # voxel-space length
        G.add_edge(u, v, path=[tuple(Gvox.nodes[u]['coord']), tuple(Gvox.nodes[v]['coord'])], length=L)

    if smooth_coords:
        taubin_smooth_graph_positions(
            G,
            iterations=smooth_iters,
            lam=smooth_lambda,
            mu=smooth_mu,
            restrict_to_deg2=smooth_only_deg2,
        )
    return G, {n: G.nodes[n]['pos'] for n in G.nodes}


def save_as_vtp(G, save_path: str):
    """
    Save the graph as VTP; node 'pos' is in voxel units. Edge 'length' stored as cell data.
    """
    node_list = list(G.nodes())
    node_positions = np.array([G.nodes[n]['pos'] for n in node_list], dtype=float)
    node_to_idx = {n: i for i, n in enumerate(node_list)}

    edges = []
    edge_lengths = []
    for u, v in G.edges():
        edges.append([node_to_idx[u], node_to_idx[v]])
        edge_data = G.edges[u, v]
        edge_lengths.append(edge_data.get('length', 0.0))

    if len(edges) == 0:
        print("Warning: Graph has no edges")
        return

    edges = np.array(edges, dtype=int)
    edge_lengths = np.array(edge_lengths, dtype=float)

    # VTK line encoding
    lines = []
    for e in edges:
        lines.extend([2, e[0], e[1]])
    lines = np.array(lines, dtype=int)

    mesh = pv.PolyData(node_positions, lines=lines)
    mesh.cell_data['length'] = edge_lengths
    mesh.save(save_path)
    print(f"Saved graph with {len(node_positions)} nodes and {len(edges)} edges to {save_path}")


def compute_betti_characteristics(G: nx.Graph) -> Tuple[int, int]:
    """b0: components, b1: cycles; unchanged by unit-space handling."""
    b0 = nx.number_connected_components(G)
    b1 = G.number_of_edges() - G.number_of_nodes() + b0
    return b0, b1


def polydata_to_networkx(polydata_object):
    """Utility for GT: positions remain whatever units the VTP uses."""
    G = nx.Graph()
    for i, pt in enumerate(polydata_object.points):
        G.add_node(i, pos=tuple(pt))
    lines = polydata_object.lines.reshape(-1, 3)[:, 1:3]
    for idx0, idx1 in lines:
        G.add_edge(idx0, idx1)
    return G


##################################################################################
# Some utilities for evaluating ablation results
##################################################################################
cfg = load_config()
def get_graph_data(dataset_name, is_ood, filename):
    if not is_ood:
        # We are operating on the full centerlines
        return load_scaled_vtp(os.path.join(cfg.setup.ALL_CENTERLINES_PATH, filename))
    # Now we need to check the dataset name since the path of vtps depends on it
    assert dataset_name in ["atm", "topcow", "costa", "kidney"], f"Unknown dataset name: {dataset_name}"
    if dataset_name in ["atm", "topcow", "costa"]:
        graph_path = os.path.join(PROJECT_ROOT_DIR, "ood_checks", dataset_name, "vtps", filename)
    else:
        graph_path = f"/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/vtp_files/{filename}"
    return load_unscaled_vtp(graph_path)


def ablate_method_results():
    """
    Iterate over the individual datasets and compute Betti errors.
    1. ATM
    2. AIIB
    3. COSTA
    4. HiPaS
    5. PARSE
    6. Pulmonary
    7. Kidney
    """
    # We generate and save some samples
    pred_dir = "/home/chinmayp/workspace/vessel_mae/implicit_fn_attempt/im_training/pc_samples/occupancy/kl_d256_m512_l4_hunyuan/atm/baseline/test_check/epoch_inference"
    save_dir_base = "/mnt/dog/chinmay/temp/res_256_samples/shape2vec"
    save_dir = os.path.join(save_dir_base, "recons")
    save_dir_gt = os.path.join(save_dir_base, "gt")
    print(f"Saving skeleton graphs to: {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(save_dir_gt, exist_ok=True)
    all_files_actual = glob.glob(os.path.join(pred_dir, "*nii.gz"))
    filename_to_betti_error_dict = {}
    for filter_string in ["ATM", "AIIB", "COSTA", "Pulmonary", "HiPaS", "PARSE"]: # The samples we are interested in
        all_files = [f for f in all_files_actual if filter_string in os.path.basename(f)]
        betti_0_error, betti_1_error = [], []
        for occ_field_nibabel in tqdm(all_files):
            print(f"Processing occ field file: {occ_field_nibabel}")
            # Now run the skeletonization protocol
            occ_field = nibabel.load(occ_field_nibabel).get_fdata()
            occ_field = (occ_field > 0.5).astype(np.uint8)
            # Region hole filling
            occ_field = binary_fill_holes(occ_field).astype(np.uint8)

            skeleton_pc = skeletonize(occ_field)
            skeleton_points = np.array(np.nonzero(skeleton_pc)).T  # (N,3) voxel coords

            filename = os.path.basename(occ_field_nibabel).replace("nii.gz", "vtp")
            # iden_str = int(os.path.basename(occ_field_nibabel).split("_")[0])
            # filename = f"ATM2022_ATM_{iden_str:03d}_0000_graph.vtp"
            try:
                G_gt = polydata_to_networkx(get_graph_data(dataset_name=None, is_ood=False, filename=filename))
            except Exception as e:
                continue

            G_pred, _ = build_graph_from_occ_file(
                skeleton_points=skeleton_points,
                clean_graph=True,
                smooth_coords=False,
                smooth_iters=50,
                smooth_lambda=0.5,
                smooth_mu=-0.58,
                smooth_only_deg2=False,
            )

            b0_gt, b1_gt = compute_betti_characteristics(G_gt)
            b0_pred, b1_pred = compute_betti_characteristics(G_pred)
            betti_1_error.append(abs(b1_gt - b1_pred))
            betti_0_error.append(abs(b0_gt - b0_pred))
            print(f"GT Betti:  b0={b0_gt}, b1={b1_gt}")
            print(f"Pred Betti: b0={b0_pred}, b1={b1_pred}")
            save_as_vtp(G_pred, os.path.join(save_dir, filename))
            save_as_vtp(G_gt, os.path.join(save_dir_gt, filename))
            filename_to_betti_error_dict[os.path.basename(occ_field_nibabel).replace("nii.gz", "vtp")] = \
                {
                    "betti_0_error": abs(b0_gt - b0_pred),
                    "betti_1_error": abs(b1_gt - b1_pred),
                }
        print(f"Mean Betti-1 error: {np.mean(betti_1_error):.4f}")
        print("Variance in Betti-1 error:", np.var(betti_1_error))
        print(f"Mean Betti-0 error: {np.mean(betti_0_error):.4f}")
        print("Variance in Betti-0 error:", np.var(betti_0_error))
        save_pickle(filename_to_betti_error_dict, os.path.join(save_dir_base, f"hunyuan_betti_errors.pkl"))


def evaluate_ood_reconstruction_performance(dataset_name, method_name):
    print(f"Using {dataset_name=} and isOOD=True")
    print("------------------------------")
    print("Evaluating on baseline methods .....")
    print("------------------------------")
    if method_name == "ours":
        print("Evaluating our method results .....")
        if dataset_name == "kidney":
            pred_dir = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/predictions"
        else:
            pred_dir = f"/home/chinmayp/workspace/vessel_mae/ood_checks/{dataset_name}/predictions"
    else:
        print(f"Evaluating baseline method results for  {method_name}.....")
        if dataset_name == "kidney":
            pred_dir = f"/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/predictions_baseline/{method_name}"
        else:
            pred_dir = f"/home/chinmayp/workspace/vessel_mae/ood_checks/{dataset_name}/predictions_baseline/{method_name}"
    # We save the graphs here for debugging purposes.
    save_dir = f"/mnt/dog/chinmay/temp/skeleton_graphs/{dataset_name}_graphs/{method_name}"
    gt_save_dir = f"/mnt/dog/chinmay/temp/skeleton_graphs/{dataset_name}_graphs/ground_truth"
    print(f"Saving skeleton graphs to: {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(gt_save_dir, exist_ok=True)

    all_files = glob.glob(os.path.join(pred_dir, "*nii.gz"))
    betti_0_error, betti_1_error = [], []
    for occ_field_nibabel in tqdm(all_files):
        print(f"Processing occ field file: {occ_field_nibabel}")
        # Now run the skeletonization protocol
        occ_field = nibabel.load(occ_field_nibabel).get_fdata()
        occ_field = (occ_field > 0.5).astype(np.uint8)
        # Region hole filling
        occ_field = binary_fill_holes(occ_field).astype(np.uint8)

        skeleton_pc = skeletonize(occ_field)
        skeleton_points = np.array(np.nonzero(skeleton_pc)).T  # (N,3) voxel coords

        filename = os.path.basename(occ_field_nibabel).replace("nii.gz", "vtp")
        G_gt = polydata_to_networkx(get_graph_data(dataset_name=dataset_name, is_ood=True, filename=filename))

        G_pred, _ = build_graph_from_occ_file(
            skeleton_points=skeleton_points,
            clean_graph=True,
            smooth_coords=False,
            smooth_iters=50, # unused
            smooth_lambda=0.5,# unused
            smooth_mu=-0.58,# unused
            smooth_only_deg2=True,# unused
        )

        b0_gt, b1_gt = compute_betti_characteristics(G_gt)
        b0_pred, b1_pred = compute_betti_characteristics(G_pred)
        betti_1_error.append(abs(b1_gt - b1_pred))
        betti_0_error.append(abs(b0_gt - b0_pred))
        print(f"GT Betti:  b0={b0_gt}, b1={b1_gt}")
        print(f"Pred Betti: b0={b0_pred}, b1={b1_pred}")
        save_as_vtp(G_pred, os.path.join(save_dir, filename))
        # We save the ground truth information as well. However, in a separate folder.
        save_as_vtp(G_gt, os.path.join(gt_save_dir, filename))
    print(f"Mean Betti-1 error: {np.mean(betti_1_error):.4f}")
    print("Variance in Betti-1 error:", np.var(betti_1_error))
    print(f"Mean Betti-0 error: {np.mean(betti_0_error):.4f}")
    print("Variance in Betti-0 error:", np.var(betti_0_error))


def evaluate_uncond_sample_statistics():
    """
    Iterate over the different diffusion model outputs and check their statistics
    """
    # We generate and save some samples
    save_dir_base = "/mnt/dog/chinmay/temp/skeleton_ablation_graphs"
    pred_dir = "/home/chinmayp/workspace/vessel_mae/diffusion_on_implicit_fn/pc_samples/kl_d256_m512_l4_d24_edm/occupancy/kl_d256_m512_l4_shape2vec/combined/baseline/epoch_inference_unconditional"
    # pred_dir = "/mnt/elephant/chinmay/centerlines_dataset/mc_fixed_volume_graphs/occupancy/resolution_256/graph_data"
    save_dir = os.path.join(save_dir_base, "gt_unconditional")
    print(f"Saving skeleton graphs to: {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    all_files_actual = glob.glob(os.path.join(pred_dir, "*nii.gz"))
    # Working on a subset
    all_files = all_files_actual[:500]
    for occ_field_nibabel in tqdm(all_files):
        print(f"Processing occ field file: {occ_field_nibabel}")
        # Now run the skeletonization protocol
        occ_field = nibabel.load(occ_field_nibabel).get_fdata()
        occ_field = (occ_field > 0.5).astype(np.uint8)
        # Region hole filling
        occ_field = binary_fill_holes(occ_field).astype(np.uint8)

        skeleton_pc = skeletonize(occ_field)
        skeleton_points = np.array(np.nonzero(skeleton_pc)).T  # (N,3) voxel coords

        filename = os.path.basename(occ_field_nibabel).replace("nii.gz", "vtp")
        G_pred, _ = build_graph_from_occ_file(
            skeleton_points=skeleton_points,
            clean_graph=True,
            smooth_coords=True,
            smooth_iters=50,
            smooth_lambda=0.5,
            smooth_mu=-0.58,
            smooth_only_deg2=True,
        )
        b0_pred, b1_pred = compute_betti_characteristics(G_pred)
        print(f"Pred Betti: b0={b0_pred}, b1={b1_pred}")
        save_as_vtp(G_pred, os.path.join(save_dir, filename))


# A temporary function to check the reconstruction quality for the Infill task.

def evaluate_infill_performance():
    pred_dir = "/home/chinmayp/workspace/vessel_mae/diffusion_on_implicit_fn/flow_matching_model/kl_d256_m512_l4_d24_fm_atm/occupancy/kl_d256_m512_l4_hunyuan/combined/with_aug/atm_infill_inference"
    # Use these two together
    # half graph dir
    # half_costa_graph_dir = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/Half_CoSTA_Dataset/test/vtps"
    all_files = glob.glob(os.path.join(pred_dir, "*nii.gz"))
    betti_0_error, betti_1_error = [], []
    for occ_field_nibabel in tqdm(all_files):
        print(f"Processing occ field file: {occ_field_nibabel}")
        # Now run the skeletonization protocol
        occ_field = nibabel.load(occ_field_nibabel).get_fdata()
        occ_field = (occ_field > 0.5).astype(np.uint8)

        skeleton_pc = skeletonize(occ_field)
        skeleton_points = np.array(np.nonzero(skeleton_pc)).T  # (N,3) voxel coords

        filename = os.path.basename(occ_field_nibabel).replace("nii.gz", "vtp")
        G_gt = polydata_to_networkx(get_graph_data(dataset_name=None, is_ood=False, filename=filename))

        G_pred, _ = build_graph_from_occ_file(
            skeleton_points=skeleton_points,
            clean_graph=False,
            smooth_coords=False,
            smooth_iters=50, # unused
            smooth_lambda=0.5,# unused
            smooth_mu=-0.58,# unused
            smooth_only_deg2=True,# unused
        )
        b0_gt, b1_gt = compute_betti_characteristics(G_gt)
        b0_pred, b1_pred = compute_betti_characteristics(G_pred)
        betti_1_error.append(abs(b1_gt - b1_pred))
        betti_0_error.append(abs(b0_gt - b0_pred))
        print(f"GT Betti:  b0={b0_gt}, b1={b1_gt}")
        print(f"Pred Betti: b0={b0_pred}, b1={b1_pred}")
        # save_as_vtp(G_pred, os.path.join(save_dir, filename))
    print(f"Mean Betti-1 error: {np.mean(betti_1_error):.4f}")
    print("Variance in Betti-1 error:", np.var(betti_1_error))
    print(f"Mean Betti-0 error: {np.mean(betti_0_error):.4f}")
    print("Variance in Betti-0 error:", np.var(betti_0_error))


# Section asked during rebuttal
def ablate_resolution_effects():
    pred_dir = "/home/chinmayp/workspace/vessel_mae/implicit_fn_attempt/im_training/pc_samples/occupancy/kl_d256_m512_l4_hunyuan/atm/with_aug/test_check/epoch_inference/various_resolutions/resolution_640/threshold_0.5"
    save_dir_base = "/mnt/dog/chinmay/temp/resolution_ablation/res_640_samples/ours"
    save_dir = os.path.join(save_dir_base, "recons")
    save_dir_gt = os.path.join(save_dir_base, "gt")
    print(f"Saving skeleton graphs to: {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(save_dir_gt, exist_ok=True)
    all_files_actual = glob.glob(os.path.join(pred_dir, "*nii.gz"))
    filename_to_betti_error_dict = {}
    for filter_string in ["ATM", "AIIB", "COSTA", "Pulmonary", "HiPaS", "PARSE"]: # The samples we are interested in
        all_files = [f for f in all_files_actual if filter_string in os.path.basename(f)]
        betti_0_error, betti_1_error = [], []
        for occ_field_nibabel in tqdm(all_files):
            print(f"Processing occ field file: {occ_field_nibabel}")
            # Now run the skeletonization protocol
            occ_field = nibabel.load(occ_field_nibabel).get_fdata()
            occ_field = (occ_field > 0.5).astype(np.uint8)
            # Region hole filling
            occ_field = binary_fill_holes(occ_field).astype(np.uint8)

            skeleton_pc = skeletonize(occ_field)
            skeleton_points = np.array(np.nonzero(skeleton_pc)).T  # (N,3) voxel coords

            filename = os.path.basename(occ_field_nibabel).replace("nii.gz", "vtp")
            try:
                G_gt = polydata_to_networkx(get_graph_data(dataset_name=None, is_ood=False, filename=filename))
            except Exception as e:
                continue
            G_pred, _ = build_graph_from_occ_file(
                skeleton_points=skeleton_points,
                clean_graph=True,
                smooth_coords=False,
                smooth_iters=50,
                smooth_lambda=0.5,
                smooth_mu=-0.58,
                smooth_only_deg2=False,
            )

            b0_gt, b1_gt = compute_betti_characteristics(G_gt)
            b0_pred, b1_pred = compute_betti_characteristics(G_pred)
            betti_1_error.append(abs(b1_gt - b1_pred))
            betti_0_error.append(abs(b0_gt - b0_pred))
            print(f"GT Betti:  b0={b0_gt}, b1={b1_gt}")
            print(f"Pred Betti: b0={b0_pred}, b1={b1_pred}")
            save_as_vtp(G_pred, os.path.join(save_dir, filename))
            save_as_vtp(G_gt, os.path.join(save_dir_gt, filename))
            filename_to_betti_error_dict[os.path.basename(occ_field_nibabel).replace("nii.gz", "vtp")] = \
                {
                    "betti_0_error": abs(b0_gt - b0_pred),
                    "betti_1_error": abs(b1_gt - b1_pred),
                }
        print(f"Mean Betti-1 error: {np.mean(betti_1_error):.4f}")
        print("Variance in Betti-1 error:", np.var(betti_1_error))
        print(f"Mean Betti-0 error: {np.mean(betti_0_error):.4f}")
        print("Variance in Betti-0 error:", np.var(betti_0_error))
        save_pickle(filename_to_betti_error_dict, os.path.join(save_dir_base, f"hunyuan_betti_errors.pkl"))


def pc_baseline_computation():
    """
    Iterate over the individual datasets and compute Betti errors.
    1. ATM
    2. AIIB
    3. COSTA
    4. HiPaS
    5. PARSE
    6. Pulmonary
    7. Kidney
    """
    pred_dir = "/mnt/dog/common_model_checkpoints/diffusion_baseline/sampled_pointclouds"
    save_dir_base = "/mnt/dog/chinmay/temp/point_cloud_baseline/"
    save_dir = os.path.join(save_dir_base, "recons")
    save_dir_gt = os.path.join(save_dir_base, "gt")
    print(f"Saving skeleton graphs to: {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(save_dir_gt, exist_ok=True)
    all_files_actual = glob.glob(os.path.join(pred_dir, "*vtp"))
    filename_to_betti_error_dict = {}
    all_files = all_files_actual
    betti_0_error, betti_1_error = [], []
    for skel_file_vtp in tqdm(all_files):
        print(f"Processing occ field file: {skel_file_vtp}")
        skeleton_point = load_unscaled_vtp(skel_file_vtp)
        filename = os.path.basename(skel_file_vtp).replace("nii.gz", "vtp")
        try:
            G_gt = polydata_to_networkx(get_graph_data(dataset_name=None, is_ood=False, filename=filename))
        except Exception as e:
            continue

        G_pred, _ = build_graph_from_occ_file(
            skeleton_points=np.asarray(skeleton_point.points),
            clean_graph=True,
            smooth_coords=False,
            smooth_iters=50,
            smooth_lambda=0.5,
            smooth_mu=-0.58,
            smooth_only_deg2=False,
        )

        b0_gt, b1_gt = compute_betti_characteristics(G_gt)
        b0_pred, b1_pred = compute_betti_characteristics(G_pred)
        betti_1_error.append(abs(b1_gt - b1_pred))
        betti_0_error.append(abs(b0_gt - b0_pred))
        print(f"GT Betti:  b0={b0_gt}, b1={b1_gt}")
        print(f"Pred Betti: b0={b0_pred}, b1={b1_pred}")
        save_as_vtp(G_pred, os.path.join(save_dir, filename))
        save_as_vtp(G_gt, os.path.join(save_dir_gt, filename))
        filename_to_betti_error_dict[os.path.basename(skel_file_vtp)] = \
            {
                "betti_0_error": abs(b0_gt - b0_pred),
                "betti_1_error": abs(b1_gt - b1_pred),
            }
    print(f"Mean Betti-1 error: {np.mean(betti_1_error):.4f}")
    print("Variance in Betti-1 error:", np.var(betti_1_error))
    print(f"Mean Betti-0 error: {np.mean(betti_0_error):.4f}")
    print("Variance in Betti-0 error:", np.var(betti_0_error))


if __name__ == "__main__":
    # ablate_method_results()
    # for dataset_name in ["kidney", "atm", "topcow", "costa"]:
    #     print(f"Evaluating results for dataset: {dataset_name}")
    #     print("===================================")
    #     evaluate_ood_reconstruction_performance(dataset_name=dataset_name, method_name="shape2vec_baseline")
    #     evaluate_ood_reconstruction_performance(dataset_name=dataset_name, method_name="ours")
    #     evaluate_ood_reconstruction_performance(dataset_name=dataset_name, method_name="hunyuan_baseline")
    evaluate_uncond_sample_statistics()
    # evaluate_infill_performance()
    # ablate_resolution_effects()
    # pc_baseline_computation()
    
