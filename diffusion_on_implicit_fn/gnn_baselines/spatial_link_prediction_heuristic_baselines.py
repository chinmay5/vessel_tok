"""
spatial_link_prediction_heuristic_baselines.py

Traditional, non-parametric link prediction baselines for the inductive spatial
link-prediction setup used by spatial_link_prediction_seal.py.

Baselines
---------
1. Common Neighbors
2. Jaccard Coefficient
3. Adamic-Adar

Evaluation protocol
-------------------
For each complete graph Y:
    1. Create incomplete graph X using the same dataset corruption as the GNN code.
    2. Score candidate missing links using only X.edge_index.
    3. Evaluate on the same positive/negative edge labels used by the neural model:
         positives = Y \ X
         negatives = hard/random non-edges of Y
    4. Save recovered heuristic graphs as .vtp.
    5. Optionally run the same infill + Betti metric path used by the SEAL code.

Leakage control
---------------
The heuristic adjacency is built from X only, never from Y. Y is used only for
constructing evaluation labels and for downstream ground-truth metric comparison.

Run directly
------------
Place this file next to spatial_link_prediction_seal.py, or keep it inside your
package next to the SEAL module, and run:

    python spatial_link_prediction_heuristic_baselines.py
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor
from torch_geometric.data import Data
from tqdm import tqdm

from sklearn.metrics import average_precision_score, roc_auc_score


# =============================================================================
# Import shim
# =============================================================================
# Supports both:
#   1. Running this file next to spatial_link_prediction_seal.py
#   2. Running it from your package path:
#      diffusion_on_implicit_fn.gnn_baselines.spatial_link_prediction_seal

from diffusion_on_implicit_fn.gnn_baselines.spatial_link_prediction_seal import (
    SpatialLinkPredictionDataset,
    compute_betti_metrics,
    full_candidate_edges,
    make_edge_labels,
    make_undirected_no_self_loops,
    remove_observed_edges_from_candidates,
    save_pyg_graph_as_vtp,
    set_reproducibility,
)

# =============================================================================
# Edge utilities
# =============================================================================


def canonical_undirected_edges(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Return unique undirected edges with row0 < row1."""
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=edge_index.device)

    u = torch.minimum(edge_index[0], edge_index[1])
    v = torch.maximum(edge_index[0], edge_index[1])

    keep = u != v
    u = u[keep]
    v = v[keep]

    if u.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=edge_index.device)

    ids = torch.unique(u * num_nodes + v)
    return torch.stack([ids // num_nodes, ids % num_nodes], dim=0)


def edge_ids(edge_index: Tensor, num_nodes: int) -> Tensor:
    edge_index = canonical_undirected_edges(edge_index, num_nodes)
    return edge_index[0] * num_nodes + edge_index[1]


def build_adjacency_sets(edge_index: Tensor, num_nodes: int) -> List[set[int]]:
    """Build Python adjacency sets from the observed incomplete graph X."""
    edge_index = canonical_undirected_edges(edge_index.detach().cpu(), num_nodes)
    adj: List[set[int]] = [set() for _ in range(num_nodes)]

    for u, v in edge_index.t().tolist():
        adj[u].add(v)
        adj[v].add(u)

    return adj


# =============================================================================
# Heuristic scores
# =============================================================================


def common_neighbors(adj: List[set[int]], u: int, v: int) -> float:
    return float(len(adj[u].intersection(adj[v])))


def jaccard_coefficient(adj: List[set[int]], u: int, v: int) -> float:
    inter = adj[u].intersection(adj[v])
    union = adj[u].union(adj[v])

    if len(union) == 0:
        return 0.0

    return float(len(inter) / len(union))


def adamic_adar(adj: List[set[int]], u: int, v: int) -> float:
    score = 0.0

    for w in adj[u].intersection(adj[v]):
        deg_w = len(adj[w])
        if deg_w > 1:
            score += 1.0 / math.log(float(deg_w))

    return float(score)


def normalize_method_name(method: str) -> str:
    method = method.lower()

    aliases = {
        "cn": "common_neighbors",
        "common_neighbours": "common_neighbors",
        "common_neighbors": "common_neighbors",
        "jaccard": "jaccard",
        "jaccard_coefficient": "jaccard",
        "jaccard_coefficients": "jaccard",
        "aa": "adamic_adar",
        "adamic_adar": "adamic_adar",
        "adamic_addr": "adamic_adar",
    }

    if method not in aliases:
        raise ValueError(
            f"Unknown method={method!r}. "
            f"Valid methods: {sorted(set(aliases.values()))}"
        )

    return aliases[method]


def score_edges_with_heuristic(
    observed_edge_index: Tensor,
    candidate_edge_index: Tensor,
    num_nodes: int,
    method: str,
) -> Tensor:
    """
    Score candidate links using only the observed incomplete graph X.

    Args:
        observed_edge_index:
            X.edge_index. This must not include held-out/test edges.

        candidate_edge_index:
            Candidate unordered node pairs, shape [2, E].

        num_nodes:
            Number of nodes.

        method:
            One of:
                - common_neighbors
                - jaccard
                - adamic_adar
    """
    method = normalize_method_name(method)

    adj = build_adjacency_sets(observed_edge_index, num_nodes)

    src = candidate_edge_index[0].detach().cpu().tolist()
    dst = candidate_edge_index[1].detach().cpu().tolist()

    scores = []

    for u, v in zip(src, dst):
        if method == "common_neighbors":
            scores.append(common_neighbors(adj, u, v))
        elif method == "jaccard":
            scores.append(jaccard_coefficient(adj, u, v))
        elif method == "adamic_adar":
            scores.append(adamic_adar(adj, u, v))
        else:
            raise RuntimeError(method)

    return torch.tensor(scores, dtype=torch.float32)


# =============================================================================
# AUC/AP evaluation
# =============================================================================


def evaluate_heuristic_on_dataset(
    dataset,
    method: str,
    neg_ratio: float = 1.0,
    hard_negative_ratio: float = 0.5,
    hard_negative_k: int = 4,
) -> Dict[str, Optional[float]]:
    """
    Evaluate one heuristic on the same sampled labels as the neural baselines.

    This computes AUC/AP on:
        positives = Y edges missing from X
        negatives = sampled non-edges of Y
    """
    all_scores = []
    all_labels = []

    method = normalize_method_name(method)

    for idx in tqdm(range(len(dataset)), desc=f"Evaluating {method}"):
        X, Y = dataset[idx]

        edge_index, labels = make_edge_labels(
            X,
            Y,
            neg_ratio=neg_ratio,
            hard_negative_ratio=hard_negative_ratio,
            hard_negative_k=hard_negative_k,
        )

        scores = score_edges_with_heuristic(
            observed_edge_index=X.edge_index,
            candidate_edge_index=edge_index,
            num_nodes=X.num_nodes,
            method=method,
        )

        all_scores.append(scores.cpu())
        all_labels.append(labels.cpu())

    y_score = torch.cat(all_scores).numpy()
    y_true = torch.cat(all_labels).numpy()

    return {
        "method": method,
        "auc": float(roc_auc_score(y_true, y_score)),
        "ap": float(average_precision_score(y_true, y_score)),
    }


# =============================================================================
# Recovered-graph generation
# =============================================================================


@torch.no_grad()
def recover_graph_with_heuristic(
    X: Data,
    method: str,
    threshold: Optional[float] = None,
    top_k: Optional[int] = None,
) -> Tuple[Data, Tensor, Tensor]:
    """
    Recover a graph by adding predicted missing edges from a heuristic.

    Important:
        Heuristic scores are not calibrated probabilities.

    Selection logic:
        - If top_k is not None:
              add the top_k highest-scoring candidate edges.
        - Else if threshold is not None:
              add all candidate edges with score >= threshold.
        - Else:
              add all candidate edges with score > 0.

    Args:
        X:
            Incomplete observed graph.

        method:
            common_neighbors, jaccard, or adamic_adar.

        threshold:
            Optional score threshold.

        top_k:
            Optional fixed edge budget. Takes precedence over threshold.
    """
    method = normalize_method_name(method)

    device = X.edge_index.device

    X.edge_index = make_undirected_no_self_loops(
        X.edge_index,
        X.num_nodes,
    )

    candidate_edges = full_candidate_edges(
        X.num_nodes,
        device,
    )

    candidate_edges = remove_observed_edges_from_candidates(
        candidate_edges=candidate_edges,
        observed_edges=X.edge_index,
        num_nodes=X.num_nodes,
    )

    scores = score_edges_with_heuristic(
        observed_edge_index=X.edge_index,
        candidate_edge_index=candidate_edges,
        num_nodes=X.num_nodes,
        method=method,
    ).to(device)

    if top_k is not None:
        k = min(int(top_k), candidate_edges.size(1))

        if k <= 0:
            keep_idx = torch.empty((0,), dtype=torch.long, device=device)
        else:
            keep_idx = torch.topk(scores, k=k, largest=True).indices

        predicted_edges = candidate_edges[:, keep_idx]
        predicted_scores = scores[keep_idx]

    else:
        if threshold is None:
            keep = scores > 0.0
        else:
            keep = scores >= float(threshold)

        predicted_edges = candidate_edges[:, keep]
        predicted_scores = scores[keep]

    recovered_edge_index = torch.cat(
        [X.edge_index, predicted_edges],
        dim=1,
    )

    recovered_edge_index = make_undirected_no_self_loops(
        recovered_edge_index,
        X.num_nodes,
    )

    recovered_graph = Data(
        x=None,
        pos=X.pos.detach().cpu(),
        edge_index=recovered_edge_index.detach().cpu(),
        num_nodes=X.num_nodes,
    )

    recovered_graph.source_file = getattr(X, "source_file", "")

    return (
        recovered_graph,
        predicted_edges.detach().cpu(),
        predicted_scores.detach().cpu(),
    )


@torch.no_grad()
def save_heuristic_recovered_graphs(
    test_dataset: SpatialLinkPredictionDataset,
    method: str,
    output_dir: str,
    threshold: Optional[float] = None,
    top_k: Optional[int] = None,
) -> None:
    """
    Save recovered test graphs for one heuristic baseline.

    File naming intentionally matches the SEAL code:
        <sample_stem>_recovered_graph.vtp

    This matters because compute_betti_metrics reconstructs the recovered graph
    path from the corresponding generated .nii.gz filename.
    """
    os.makedirs(output_dir, exist_ok=True)

    method = normalize_method_name(method)

    for idx in tqdm(
        range(len(test_dataset)),
        desc=f"Saving recovered graphs: {method}",
    ):
        X, Y = test_dataset[idx]

        recovered_graph, predicted_edges, predicted_scores = recover_graph_with_heuristic(
            X=X,
            method=method,
            threshold=threshold,
            top_k=top_k,
        )

        stem = Path(getattr(Y, "source_file", f"sample_{idx:04d}")).stem
        out_file = os.path.join(output_dir, f"{stem}_recovered_graph.vtp")

        save_pyg_graph_as_vtp(recovered_graph, out_file)

        print(
            f"Saved {out_file} | "
            f"nodes={recovered_graph.num_nodes} | "
            f"predicted_missing_edges={predicted_edges.size(1)} | "
            f"saved_directed_edges={recovered_graph.edge_index.size(1)}"
        )


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    """
    Direct baseline comparison runner.

    This does three things for each heuristic:
        1. Compute AUC/AP.
        2. Save recovered .vtp graphs.
        3. Compute infill and Betti metrics.
    """
    # -------------------------------------------------------------------------
    # Keep these settings synchronized with spatial_link_prediction_seal.py.
    # -------------------------------------------------------------------------
    SEED = 42

    NEG_RATIO = 1.0
    HARD_NEGATIVE_RATIO = 0.5
    HARD_NEGATIVE_K = 4

    DROP_PERCENT = 0.05
    DROP_K = 20
    MIN_KEEP = 0

    # -------------------------------------------------------------------------
    # Heuristic graph-recovery settings.
    # -------------------------------------------------------------------------
    # Heuristic scores are not probabilities.
    #
    # HEURISTIC_THRESHOLD = None and HEURISTIC_TOP_K = None:
    #     add all candidate edges with score > 0.
    #
    # HEURISTIC_TOP_K = 100:
    #     add exactly up to 100 highest-scoring candidate edges per graph.
    #
    # If HEURISTIC_TOP_K is not None, it takes precedence over threshold.
    # -------------------------------------------------------------------------
    HEURISTIC_THRESHOLD: Optional[float] = None
    HEURISTIC_TOP_K: Optional[int] = None

    # -------------------------------------------------------------------------
    # Metric switches.
    # -------------------------------------------------------------------------
    SAVE_RECOVERED_GRAPHS = True

    methods = [
        "common_neighbors",
        "jaccard",
        "adamic_adar",
    ]

    save_dir = "/shares/menze.dqbm.uzh/chinmay/model_output/vessel_mae/link_pred_ablations/heuristic_baseline"
    os.makedirs(save_dir, exist_ok=True)

    set_reproducibility(SEED)

    test_dataset = SpatialLinkPredictionDataset(
        split="test",
        percent=DROP_PERCENT,
        k=DROP_K,
        base_seed=SEED,
        min_keep=MIN_KEEP,
    )

    results = []

    for method in methods:
        method = normalize_method_name(method)

        # ---------------------------------------------------------------------
        # AUC/AP on sampled positive/negative candidate labels.
        # ---------------------------------------------------------------------
        metrics = evaluate_heuristic_on_dataset(
            dataset=test_dataset,
            method=method,
            neg_ratio=NEG_RATIO,
            hard_negative_ratio=HARD_NEGATIVE_RATIO,
            hard_negative_k=HARD_NEGATIVE_K,
        )

        results.append(metrics)

        print(
            f"{method}: "
            f"AUC={metrics['auc']:.6f}, "
            f"AP={metrics['ap']:.6f}"
        )

        # ---------------------------------------------------------------------
        # Recovered graph saving.
        # ---------------------------------------------------------------------
        if SAVE_RECOVERED_GRAPHS:
            method_output_dir = os.path.join(
                save_dir,
                normalize_method_name(method),
            )

            save_heuristic_recovered_graphs(
                test_dataset=test_dataset,
                method=method,
                output_dir=method_output_dir,
                threshold=HEURISTIC_THRESHOLD,
                top_k=HEURISTIC_TOP_K,
            )

            compute_betti_metrics(
                prediction_dir=method_output_dir,
            )

    print("\nAUC/AP summary")
    for row in results:
        print(row)


if __name__ == "__main__":
    main()