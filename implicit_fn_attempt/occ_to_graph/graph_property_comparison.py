# Fast graph distribution comparison.
# Computes:
#   - properties:
#       edge_length
#       degree
#       largest_component_fraction
#       cycle_rank
#       component_fraction
#       betti0
#       tortuosity
#       edge_abngle
#   - metric:
#       W1_wasserstein

from __future__ import annotations

import os
import glob
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import networkx as nx

from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import vtk


FEATURES = [
    "edge_length",
    "degree",
    "largest_component_fraction",
    "cycle_rank",
    "component_fraction",
    "betti0",
    "tortuosity",
    "edge_angle",
]


def load_spatial_graph_from_vtp(vtp_path: str) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(vtp_path)
    reader.Update()
    poly = reader.GetOutput()

    pts = poly.GetPoints()
    if pts is None:
        raise ValueError(f"No points in {vtp_path}")

    n = pts.GetNumberOfPoints()
    coords = np.array([pts.GetPoint(i) for i in range(n)], dtype=np.float64)

    lines = poly.GetLines()
    if lines is None or lines.GetNumberOfCells() == 0:
        raise ValueError(f"No LINES in {vtp_path}")

    lines.InitTraversal()
    id_list = vtk.vtkIdList()

    edges = []
    for _ in range(lines.GetNumberOfCells()):
        lines.GetNextCell(id_list)
        m = id_list.GetNumberOfIds()
        if m < 2:
            continue

        prev = id_list.GetId(0)
        for k in range(1, m):
            cur = id_list.GetId(k)
            u, v = int(prev), int(cur)

            if u != v:
                a, b = (u, v) if u < v else (v, u)
                edges.append((a, b))

            prev = cur

    return coords, list(set(edges))


def build_nx_graph(coords: np.ndarray, edges: List[Tuple[int, int]]) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(int(coords.shape[0])))

    for u, v in edges:
        w = float(np.linalg.norm(coords[u] - coords[v]))
        G.add_edge(u, v, weight=w)

    return G


def edge_lengths(coords: np.ndarray, edges: List[Tuple[int, int]]) -> np.ndarray:
    if not edges:
        return np.array([], dtype=np.float64)

    p = coords[[u for u, _ in edges]]
    q = coords[[v for _, v in edges]]

    return np.linalg.norm(p - q, axis=1)


def edge_angles(coords: np.ndarray, edges: List[Tuple[int, int]]) -> np.ndarray:
    """
    Computes angles in degrees between pairs of incident edges at every node.

    For a node connected to neighbors a, b, c, this computes:
      angle(a-node-b), angle(a-node-c), angle(b-node-c)

    This captures local branching geometry.
    """
    if not edges:
        return np.array([], dtype=np.float64)

    incident = {}

    for u, v in edges:
        incident.setdefault(u, []).append(v)
        incident.setdefault(v, []).append(u)

    angles = []

    for center, neighbors in incident.items():
        if len(neighbors) < 2:
            continue

        for i in range(len(neighbors)):
            for j in range(i + 1, len(neighbors)):
                a = coords[neighbors[i]] - coords[center]
                b = coords[neighbors[j]] - coords[center]

                na = np.linalg.norm(a)
                nb = np.linalg.norm(b)

                if na <= 1e-12 or nb <= 1e-12:
                    continue

                cosang = float(np.dot(a, b) / (na * nb))
                cosang = np.clip(cosang, -1.0, 1.0)

                angle_deg = np.degrees(np.arccos(cosang))
                angles.append(angle_deg)

    return np.asarray(angles, dtype=np.float64)


def tortuosity_samples(
    coords: np.ndarray,
    G: nx.Graph,
    num_pairs: int = 100,
    seed: int = 0,
) -> np.ndarray:
    """
    Computes sampled tortuosity values.

    tortuosity = graph shortest-path distance / Euclidean distance

    Values close to 1 mean nearly straight paths.
    Larger values mean more indirect, curved, or winding paths.

    This is computed on the largest connected component only.
    """
    comps = list(nx.connected_components(G))
    if not comps:
        return np.array([], dtype=np.float64)

    gcc = max(comps, key=len)
    H = G.subgraph(gcc).copy()

    if H.number_of_nodes() < 2 or H.number_of_edges() == 0:
        return np.array([], dtype=np.float64)

    rng = np.random.default_rng(seed)
    nodes = np.array(list(H.nodes()), dtype=np.int64)

    vals = []

    for _ in range(num_pairs):
        u, v = rng.choice(nodes, size=2, replace=False)

        euclidean_dist = float(np.linalg.norm(coords[u] - coords[v]))
        if euclidean_dist <= 1e-12:
            continue

        try:
            graph_dist = nx.shortest_path_length(
                H,
                int(u),
                int(v),
                weight="weight",
            )
            vals.append(float(graph_dist) / euclidean_dist)
        except nx.NetworkXNoPath:
            continue

    return np.asarray(vals, dtype=np.float64)


def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    if a.size == 0 or b.size == 0:
        return float("nan")

    a.sort()
    b.sort()

    n = max(a.size, b.size)
    qs = np.linspace(0, 1, n, endpoint=True)

    return float(np.mean(np.abs(np.quantile(a, qs) - np.quantile(b, qs))))


def pool_samples(samples_list: List[np.ndarray]) -> np.ndarray:
    if not samples_list:
        return np.array([], dtype=np.float64)

    nonempty = [s for s in samples_list if s is not None and s.size]

    if not nonempty:
        return np.array([], dtype=np.float64)

    return np.concatenate(nonempty, axis=0)


def subsample_for_metrics(
    x: np.ndarray,
    max_samples: Optional[int],
    seed: int = 0,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]

    if max_samples is None or x.size <= max_samples:
        return x

    rng = np.random.default_rng(seed)
    return rng.choice(x, size=max_samples, replace=False)


def per_graph_distributions(
    coords: np.ndarray,
    edges: List[Tuple[int, int]],
    tortuosity_pairs: int = 100,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    G = build_nx_graph(coords, edges)

    deg = np.array([d for _, d in G.degree()], dtype=np.float64)
    elen = edge_lengths(coords, edges)
    angles = edge_angles(coords, edges)
    tort = tortuosity_samples(
        coords=coords,
        G=G,
        num_pairs=tortuosity_pairs,
        seed=seed,
    )

    comps = list(nx.connected_components(G))
    n_nodes = max(1, G.number_of_nodes())

    component_fraction = np.array(
        [len(c) / n_nodes for c in comps],
        dtype=np.float64,
    )

    largest_component_fraction = (
        max(len(c) for c in comps) / n_nodes
        if comps else 0.0
    )

    betti0 = float(len(comps))

    cycle_rank = float(
        G.number_of_edges()
        - G.number_of_nodes()
        + len(comps)
    )

    return {
        "edge_length": elen,
        "degree": deg,
        "largest_component_fraction": np.array(
            [largest_component_fraction],
            dtype=np.float64,
        ),
        "cycle_rank": np.array([cycle_rank], dtype=np.float64),
        "component_fraction": component_fraction,
        "betti0": np.array([betti0], dtype=np.float64),
        "tortuosity": tort,
        "edge_angle": angles,
    }


def _process_one_file(
    args: Tuple[str, int, int]
) -> Tuple[str, Dict[str, np.ndarray], Optional[str]]:
    path, tortuosity_pairs, seed = args

    try:
        coords, edges = load_spatial_graph_from_vtp(path)

        feats = per_graph_distributions(
            coords=coords,
            edges=edges,
            tortuosity_pairs=tortuosity_pairs,
            seed=seed,
        )

        return os.path.basename(path), feats, None

    except Exception as e:
        return os.path.basename(path), {}, f"{type(e).__name__}: {e}"


def collect_folder_samples_mp(
    folder: str,
    pattern: str = "*.vtp",
    tortuosity_pairs: int = 100,
    seed: int = 0,
    max_workers: Optional[int] = 8,
    desc: str = "Processing",
    max_samples: Optional[int] = None,
) -> Tuple[Dict[str, List[np.ndarray]], List[Tuple[str, str]]]:

    paths = sorted(glob.glob(os.path.join(folder, pattern)))

    if not paths:
        raise FileNotFoundError(f"No {pattern} in {folder}")

    if max_samples is not None:
        paths = paths[:min(max_samples, len(paths))]

    out: Dict[str, List[np.ndarray]] = {
        f: [] for f in FEATURES
    }

    errors: List[Tuple[str, str]] = []

    jobs = [
        (p, tortuosity_pairs, seed + i)
        for i, p in enumerate(paths)
    ]

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_process_one_file, j) for j in jobs]

        pbar = tqdm(
            as_completed(futures),
            total=len(futures),
            desc=desc,
            unit="file",
            dynamic_ncols=True,
            smoothing=0.05,
        )

        for fut in pbar:
            fname, feats, err = fut.result()

            if err is not None:
                errors.append((fname, err))
                pbar.set_postfix({"errors": len(errors)})
                continue

            for k in FEATURES:
                out[k].append(feats.get(k, np.array([], dtype=np.float64)))

            pbar.set_postfix({"errors": len(errors)})

    return out, errors


@dataclass
class DistributionCompareConfig:
    pattern: str = "*.vtp"
    seed: int = 0
    max_workers: Optional[int] = 8
    max_samples: Optional[int] = None

    metric_max_samples: Optional[int] = 20000
    # 5000 = faster
    # 20000 = more stable
    # None = exact but slower

    tortuosity_pairs: int = 100
    # 25 = faster
    # 100 = reasonable
    # 300 = more stable but slower


def compare_folders_distributions_mp(
    baseline_folder: str,
    generated_folder: str,
    cfg: DistributionCompareConfig = DistributionCompareConfig(),
) -> Dict[str, object]:

    base, base_errs = collect_folder_samples_mp(
        baseline_folder,
        pattern=cfg.pattern,
        tortuosity_pairs=cfg.tortuosity_pairs,
        seed=cfg.seed,
        max_workers=cfg.max_workers,
        desc="Baseline folder",
        max_samples=cfg.max_samples,
    )

    gen, gen_errs = collect_folder_samples_mp(
        generated_folder,
        pattern=cfg.pattern,
        tortuosity_pairs=cfg.tortuosity_pairs,
        seed=cfg.seed + 10_000,
        max_workers=cfg.max_workers,
        desc="Generated folder",
        max_samples=cfg.max_samples,
    )

    pooled_base = {
        f: pool_samples(base[f])
        for f in tqdm(
            FEATURES,
            desc="Pooling baseline samples",
            unit="feature",
            dynamic_ncols=True,
        )
    }

    pooled_gen = {
        f: pool_samples(gen[f])
        for f in tqdm(
            FEATURES,
            desc="Pooling generated samples",
            unit="feature",
            dynamic_ncols=True,
        )
    }

    rows = []

    for i, f in enumerate(
        tqdm(
            FEATURES,
            desc="Computing W1",
            unit="feature",
            dynamic_ncols=True,
        )
    ):
        base_metric_samples = subsample_for_metrics(
            pooled_base[f],
            max_samples=cfg.metric_max_samples,
            seed=cfg.seed + i,
        )

        gen_metric_samples = subsample_for_metrics(
            pooled_gen[f],
            max_samples=cfg.metric_max_samples,
            seed=cfg.seed + 10_000 + i,
        )

        w1 = wasserstein_1d(base_metric_samples, gen_metric_samples)

        rows.append({
            "feature": f,
            "W1_wasserstein": w1,
        })

    distances_df = (
        pd.DataFrame(rows)
        .set_index("feature")
        .sort_values("W1_wasserstein", ascending=False)
    )

    return {
        "distances": distances_df,
        "pooled_samples": {
            "baseline": pooled_base,
            "generated": pooled_gen,
        },
        "errors": {
            "baseline": base_errs,
            "generated": gen_errs,
        },
    }


# ---------------- Main ----------------
if __name__ == "__main__":
    import pickle
    import time

    cfg = DistributionCompareConfig(
        pattern="*.vtp",
        max_workers=8,
        max_samples=None,
        metric_max_samples=40000,
        tortuosity_pairs=100,
        seed=42,
    )

    base_dir = "/mnt/dog/chinmay/temp/skeleton_ablation_graphs"

    for folder_name in ["shape2vec", "ours", "hunyuan"]:
        print("Conditional metric evaluation for folder:", folder_name)

        baseline = os.path.join(base_dir, "ground_truth")
        generated = os.path.join(base_dir, folder_name)

        start_time = time.time()

        out = compare_folders_distributions_mp(
            baseline_folder=baseline,
            generated_folder=generated,
            cfg=cfg,
        )

        with open(os.path.join(base_dir, f"occ_to_graph_{folder_name}.pkl"), "wb") as f:
            pickle.dump(out, f)

        print("\n=== W1 distribution distances ===")
        print(out["distances"])

        print("Baseline errors:", len(out["errors"]["baseline"]))
        print("Generated errors:", len(out["errors"]["generated"]))

        total_time = time.time() - start_time
        print(f"\nTotal time taken: {total_time / 60:.2f} minutes")

    for folder_name in ["shape2vec_unconditional", "ours_unconditional", "hunyuan_unconditional"]:
        print("Unconditional metric evaluation for folder:", folder_name)

        baseline = os.path.join(base_dir, "gt_unconditional")
        generated = os.path.join(base_dir, folder_name)

        start_time = time.time()

        out = compare_folders_distributions_mp(
            baseline_folder=baseline,
            generated_folder=generated,
            cfg=cfg,
        )

        with open(os.path.join(base_dir, f"occ_to_graph_{folder_name}.pkl"), "wb") as f:
            pickle.dump(out, f)

        print("\n=== W1 distribution distances ===")
        print(out["distances"])

        print("Baseline errors:", len(out["errors"]["baseline"]))
        print("Generated errors:", len(out["errors"]["generated"]))

        total_time = time.time() - start_time
        print(f"\nTotal time taken: {total_time / 60:.2f} minutes")