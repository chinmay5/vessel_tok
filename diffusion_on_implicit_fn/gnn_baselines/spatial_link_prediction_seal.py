"""
spatial_link_prediction_seal.py

SEAL-style inductive spatial GNN link prediction using PyTorch Geometric.

Major changes from the original SpatialGraphSAGELinkPredictor baseline
---------------------------------------------------------------------
Original GNN baseline:
    complete/incomplete graph X -> node embeddings -> pairwise edge MLP decoder

SEAL-style baseline in this file:
    candidate edge (u, v)
        -> extract k-hop enclosing subgraph from the observed incomplete graph X
        -> apply DRNL structural labels to nodes in that enclosing subgraph
        -> run a GNN over the enclosing subgraph
        -> classify the whole subgraph as link / non-link

Leakage control
---------------
For both training and inference, SEAL subgraphs are extracted from X only.
X is the corrupted/incomplete graph. The complete graph Y is used only to create
labels. Therefore the model does not message-pass over the missing positive edge.

Run directly
------------
    python spatial_link_prediction_seal.py

The companion file spatial_link_prediction_heuristic_baselines.py evaluates:
    - Common Neighbors
    - Jaccard Coefficient
    - Adamic-Adar
"""

from __future__ import annotations

import glob
import os
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pyvista as pv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import (
    k_hop_subgraph,
    negative_sampling,
    remove_self_loops,
    subgraph,
    to_undirected,
)
from tqdm import tqdm

from diffusion_on_implicit_fn.flow_matching_model.patch_creation import drop_knn_neighborhood_single, _ensure_min_keep
from environment_setup import PROJECT_ROOT_DIR, load_config
from implicit_fn_attempt.im_ablations.compute_recons_metric_at_different_res import (
    compute_chamfer,
    iou_computation,
)
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp

from implicit_fn_attempt.im_metrics.cl_dice import ClDiceMetric
from utils.file_utils import load_pickle

cfg = load_config()


# =============================================================================
# Reproducibility
# =============================================================================


def set_reproducibility(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# Graph utilities
# =============================================================================


def make_undirected_no_self_loops(edge_index: Tensor, num_nodes: int) -> Tensor:
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    return edge_index


def canonical_undirected_edges(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Convert edges to unique undirected upper-triangle form."""
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=edge_index.device)

    edge_index, _ = remove_self_loops(edge_index)
    u = torch.minimum(edge_index[0], edge_index[1])
    v = torch.maximum(edge_index[0], edge_index[1])

    keep = u != v
    u = u[keep]
    v = v[keep]

    if u.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=edge_index.device)

    edge_ids = torch.unique(u * num_nodes + v)
    return torch.stack([edge_ids // num_nodes, edge_ids % num_nodes], dim=0)


def mesh_to_pyg_data(mesh, source_file: str = "") -> Data:
    """Convert a scaled PyVista centerline mesh into a PyG graph."""
    pos = torch.tensor(np.asarray(mesh.points), dtype=torch.float32)
    num_nodes = pos.size(0)

    lines = np.asarray(mesh.lines)
    if lines.size == 0:
        raise ValueError(f"No line cells found in {source_file}")

    if lines.size % 3 != 0:
        raise ValueError(
            f"Expected line-cell format [2, u, v] repeated. "
            f"Got flat lines array length {lines.size} in {source_file}."
        )

    lines = lines.reshape(-1, 3)
    if not np.all(lines[:, 0] == 2):
        raise ValueError(f"This loader expects 2-point line cells in {source_file}.")

    edge_index_e2 = torch.tensor(lines[:, 1:], dtype=torch.long)
    edge_index = edge_index_e2.t().contiguous()
    edge_index = make_undirected_no_self_loops(edge_index, num_nodes)

    data = Data(x=None, pos=pos, edge_index=edge_index, num_nodes=num_nodes)
    data.source_file = source_file
    return data


def load_vtp_as_pyg(filename: str) -> Data:
    basename = os.path.basename(filename)
    mesh = load_scaled_vtp(os.path.join(cfg.setup.ALL_CENTERLINES_PATH, basename))
    return mesh_to_pyg_data(mesh, source_file=basename)


def full_candidate_edges(num_nodes: int, device: torch.device) -> Tensor:
    node_ids = torch.arange(num_nodes, device=device)
    return torch.combinations(node_ids, r=2).t().contiguous()


def remove_observed_edges_from_candidates(
    candidate_edges: Tensor,
    observed_edges: Tensor,
    num_nodes: int,
) -> Tensor:
    observed_edges = canonical_undirected_edges(observed_edges, num_nodes)
    obs_ids = observed_edges[0] * num_nodes + observed_edges[1]
    cand_ids = candidate_edges[0] * num_nodes + candidate_edges[1]
    return candidate_edges[:, ~torch.isin(cand_ids, obs_ids)]


def observed_degree(edge_index: Tensor, num_nodes: int) -> Tensor:
    edge_index = make_undirected_no_self_loops(edge_index, num_nodes)
    deg = torch.zeros(num_nodes, dtype=torch.float32, device=edge_index.device)
    if edge_index.numel() > 0:
        deg.index_add_(
            0,
            edge_index[0],
            torch.ones(edge_index.size(1), dtype=torch.float32, device=edge_index.device),
        )
    return deg.view(num_nodes, 1)


def normalized_node_index(num_nodes: int, device: torch.device) -> Tensor:
    if num_nodes <= 1:
        return torch.zeros((num_nodes, 1), dtype=torch.float32, device=device)
    idx = torch.arange(num_nodes, dtype=torch.float32, device=device)
    idx = idx / float(num_nodes - 1)
    return idx.view(num_nodes, 1)


def make_node_features(
    data: Data,
    use_node_numbering: bool = True,
    use_degree_features: bool = True,
) -> Tensor:
    """Node features used inside SEAL subgraphs."""
    x_parts = [data.pos]
    num_nodes = data.num_nodes
    device = data.pos.device

    if use_node_numbering:
        idx = normalized_node_index(num_nodes, device)
        idx_angle = 2.0 * np.pi * idx
        idx_sin = torch.sin(idx_angle)
        idx_cos = torch.cos(idx_angle)
        x_parts.extend([idx, idx_sin, idx_cos])

    if use_degree_features:
        deg = observed_degree(data.edge_index, num_nodes)
        deg_norm = deg / deg.max().clamp_min(1.0)
        isolated = (deg == 0).float()
        x_parts.extend([deg_norm, isolated])

    return torch.cat(x_parts, dim=-1)


# =============================================================================
# Dataset
# =============================================================================


class SpatialLinkPredictionDataset(Dataset):
    """Loads complete graphs and dynamically creates incomplete graphs."""

    def __init__(
        self,
        split: str,
        percent: float = 0.05,
        k: int = 20,
        base_seed: int = 42,
        min_keep: int = 2000,
    ):
        super().__init__()
        assert split in ["train", "val", "test"], f"Invalid split: {split}"

        self.split = split
        self.percent = percent
        self.k = k
        self.base_seed = base_seed
        self.epoch = 0
        self.min_keep = min_keep

        base_location = os.path.join(
            PROJECT_ROOT_DIR,
            "implicit_fn_attempt",
            "im_dataset",
            "individual_datasets",
        )
        split_file = os.path.join(base_location, f"{split}_combined_files.pkl")
        self.data = load_pickle(split_file)

        print(f"Original length of {split} dataset: {len(self.data)}")
        self.data = [x for x in self.data if "ATM" in x]
        print(f"After filtering for only ATM samples, length of {split} dataset: {len(self.data)}")

        if len(self.data) == 0:
            raise RuntimeError(f"No files found for split={split} at {split_file}")

        self.complete_graphs = [load_vtp_as_pyg(str(f)) for f in self.data]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.complete_graphs)

    def __getitem__(self, idx: int) -> Tuple[Data, Data]:
        Y = self.complete_graphs[idx]
        X = self.make_incomplete_graph(Y, idx)
        return X, Y

    def make_incomplete_graph(self, Y: Data, idx: int) -> Data:
        seed = self.base_seed + idx
        if self.split == "train":
            seed = self.base_seed + self.epoch * len(self) + idx

        devices = [Y.pos.device.index] if Y.pos.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if Y.pos.is_cuda:
                torch.cuda.manual_seed_all(seed)

            _, keep_mask = drop_knn_neighborhood_single(
                point_cloud=Y.pos[:, :3],
                percent=self.percent,
                k=self.k,
            )

            if self.min_keep > 0:
                effective_min_keep = min(self.min_keep, max(1, Y.num_nodes - 1))
                keep_mask = _ensure_min_keep(keep_mask, min_keep=effective_min_keep)

        edge_index_x, _ = subgraph(
            subset=keep_mask,
            edge_index=Y.edge_index,
            relabel_nodes=False,
            num_nodes=Y.num_nodes,
            return_edge_mask=False,
        )
        edge_index_x = make_undirected_no_self_loops(edge_index_x, Y.num_nodes)

        X = Data(x=None, pos=Y.pos, edge_index=edge_index_x, num_nodes=Y.num_nodes)
        X.source_file = getattr(Y, "source_file", "")
        X.keep_mask = keep_mask
        return X


# =============================================================================
# Labels and negatives
# =============================================================================


def edges_in_y_not_x(X: Data, Y: Data) -> Tensor:
    num_nodes = Y.num_nodes
    x_edges = canonical_undirected_edges(X.edge_index, num_nodes)
    y_edges = canonical_undirected_edges(Y.edge_index, num_nodes)

    x_ids = x_edges[0] * num_nodes + x_edges[1]
    y_ids = y_edges[0] * num_nodes + y_edges[1]

    missing_mask = ~torch.isin(y_ids, x_ids)
    pos_edges = y_edges[:, missing_mask]

    if pos_edges.size(1) == 0:
        raise RuntimeError("No positive missing edges found.")

    return pos_edges


def sample_knn_hard_negatives(
    pos: Tensor,
    y_edge_index: Tensor,
    num_neg_samples: int,
    k: int = 20,
) -> Tensor:
    device = pos.device
    num_nodes = pos.size(0)

    if num_nodes <= 1:
        raise RuntimeError("Cannot sample negatives from graph with <= 1 node.")

    k = min(k, num_nodes - 1)
    dists = torch.cdist(pos[:, :3], pos[:, :3])
    dists.fill_diagonal_(float("inf"))

    knn_idx = torch.topk(dists, k=k, largest=False, dim=1).indices
    src = torch.arange(num_nodes, device=device).view(-1, 1).expand_as(knn_idx)
    dst = knn_idx

    candidate_edges = torch.stack([src.reshape(-1), dst.reshape(-1)], dim=0)
    candidate_edges = canonical_undirected_edges(candidate_edges, num_nodes)
    y_edges = canonical_undirected_edges(y_edge_index, num_nodes)

    candidate_ids = candidate_edges[0] * num_nodes + candidate_edges[1]
    y_ids = y_edges[0] * num_nodes + y_edges[1]
    hard_ids = candidate_ids[~torch.isin(candidate_ids, y_ids)]

    if hard_ids.numel() == 0:
        raise RuntimeError(f"No kNN hard negatives found with k={k}. Increase HARD_NEGATIVE_K.")

    if hard_ids.numel() >= num_neg_samples:
        perm = torch.randperm(hard_ids.numel(), device=device)
        chosen = hard_ids[perm[:num_neg_samples]]
    else:
        rand_idx = torch.randint(0, hard_ids.numel(), (num_neg_samples,), device=device)
        chosen = hard_ids[rand_idx]

    return torch.stack([chosen // num_nodes, chosen % num_nodes], dim=0)


def sample_random_negatives(Y: Data, num_neg_samples: int) -> Tensor:
    if num_neg_samples <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=Y.edge_index.device)

    oversample = max(num_neg_samples * 2, num_neg_samples + 10)
    neg_edges = negative_sampling(
        edge_index=Y.edge_index,
        num_nodes=Y.num_nodes,
        num_neg_samples=oversample,
        method="sparse",
    )
    neg_edges = canonical_undirected_edges(neg_edges, Y.num_nodes)

    if neg_edges.size(1) == 0:
        raise RuntimeError("Random negative sampling returned no negatives.")

    if neg_edges.size(1) >= num_neg_samples:
        perm = torch.randperm(neg_edges.size(1), device=neg_edges.device)
        return neg_edges[:, perm[:num_neg_samples]]

    ids = neg_edges[0] * Y.num_nodes + neg_edges[1]
    rand_idx = torch.randint(0, ids.numel(), (num_neg_samples,), device=ids.device)
    chosen = ids[rand_idx]
    return torch.stack([chosen // Y.num_nodes, chosen % Y.num_nodes], dim=0)


def sample_mixed_negatives(
    Y: Data,
    num_neg_samples: int,
    hard_negative_ratio: float = 0.7,
    hard_negative_k: int = 20,
) -> Tensor:
    hard_negative_ratio = max(0.0, min(1.0, float(hard_negative_ratio)))
    num_hard = int(round(num_neg_samples * hard_negative_ratio))
    num_random = num_neg_samples - num_hard

    neg_parts = []
    if num_hard > 0:
        neg_parts.append(
            sample_knn_hard_negatives(
                pos=Y.pos,
                y_edge_index=Y.edge_index,
                num_neg_samples=num_hard,
                k=hard_negative_k,
            )
        )
    if num_random > 0:
        neg_parts.append(sample_random_negatives(Y=Y, num_neg_samples=num_random))

    neg_edges = torch.cat(neg_parts, dim=1)
    neg_edges = canonical_undirected_edges(neg_edges, Y.num_nodes)

    if neg_edges.size(1) >= num_neg_samples:
        perm = torch.randperm(neg_edges.size(1), device=neg_edges.device)
        return neg_edges[:, perm[:num_neg_samples]]

    ids = neg_edges[0] * Y.num_nodes + neg_edges[1]
    rand_idx = torch.randint(0, ids.numel(), (num_neg_samples,), device=ids.device)
    chosen = ids[rand_idx]
    return torch.stack([chosen // Y.num_nodes, chosen % Y.num_nodes], dim=0)


def make_edge_labels(
    X: Data,
    Y: Data,
    neg_ratio: float = 1.0,
    hard_negative_ratio: float = 0.7,
    hard_negative_k: int = 20,
) -> Tuple[Tensor, Tensor]:
    pos_edges = edges_in_y_not_x(X, Y)
    num_neg = max(1, int(pos_edges.size(1) * neg_ratio))
    neg_edges = sample_mixed_negatives(
        Y=Y,
        num_neg_samples=num_neg,
        hard_negative_ratio=hard_negative_ratio,
        hard_negative_k=hard_negative_k,
    )

    edge_index = torch.cat([pos_edges, neg_edges], dim=1)
    labels = torch.cat(
        [
            torch.ones(pos_edges.size(1), device=edge_index.device),
            torch.zeros(neg_edges.size(1), device=edge_index.device),
        ],
        dim=0,
    )
    return edge_index, labels


# =============================================================================
# SEAL subgraph construction
# =============================================================================


def _bfs_shortest_path_lengths(edge_index: Tensor, num_nodes: int, source: int) -> Tensor:
    """Unweighted BFS distances used by DRNL. Unreachable nodes get a large value."""
    device = edge_index.device
    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    if edge_index.numel() > 0:
        for u, v in edge_index.detach().cpu().t().tolist():
            adj[u].append(v)

    inf = 10**9
    dist = [inf] * num_nodes
    dist[source] = 0
    q: deque[int] = deque([source])

    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == inf:
                dist[v] = dist[u] + 1
                q.append(v)

    return torch.tensor(dist, dtype=torch.long, device=device)


def drnl_node_labeling(edge_index: Tensor, num_nodes: int, src: int, dst: int, max_z: int) -> Tensor:
    """
    Double-Radius Node Labeling from SEAL.

    Target endpoints receive label 1. Unreachable nodes receive label 0.
    Other labels encode the pair of shortest-path distances to the two endpoints.
    """
    d_src = _bfs_shortest_path_lengths(edge_index, num_nodes, src)
    d_dst = _bfs_shortest_path_lengths(edge_index, num_nodes, dst)

    inf = 10**9
    z = torch.zeros(num_nodes, dtype=torch.long, device=edge_index.device)

    reachable = (d_src < inf) & (d_dst < inf)
    d = d_src + d_dst
    min_d = torch.minimum(d_src, d_dst)
    half_d = d // 2
    z_val = 1 + min_d + half_d * (half_d + (d % 2) - 1)

    z[reachable] = z_val[reachable]
    z[src] = 1
    z[dst] = 1
    z = torch.clamp(z, min=0, max=max_z)
    return z


def extract_seal_subgraph(
    X: Data,
    src: int,
    dst: int,
    label: float,
    num_hops: int,
    max_z: int,
    use_node_numbering: bool,
    use_degree_features: bool,
) -> Data:
    """
    Convert one candidate edge into one SEAL graph-classification example.

    Important: subgraph extraction uses X.edge_index only, so missing positives in
    Y are not leaked into message passing.
    """
    node_idx = torch.tensor([src, dst], dtype=torch.long, device=X.edge_index.device)
    subset, sub_edge_index, mapping, _ = k_hop_subgraph(
        node_idx=node_idx,
        num_hops=num_hops,
        edge_index=X.edge_index,
        relabel_nodes=True,
        num_nodes=X.num_nodes,
    )

    sub_pos = X.pos[subset]
    sub_data_for_features = Data(
        x=None,
        pos=sub_pos,
        edge_index=sub_edge_index,
        num_nodes=subset.numel(),
    )
    sub_x = make_node_features(
        sub_data_for_features,
        use_node_numbering=use_node_numbering,
        use_degree_features=use_degree_features,
    )

    src_sub = int(mapping[0].item())
    dst_sub = int(mapping[1].item())
    z = drnl_node_labeling(
        edge_index=sub_edge_index,
        num_nodes=subset.numel(),
        src=src_sub,
        dst=dst_sub,
        max_z=max_z,
    )

    return Data(
        x=sub_x,
        pos=sub_pos,
        edge_index=sub_edge_index,
        z=z,
        y=torch.tensor([label], dtype=torch.float32, device=X.edge_index.device),
        target_edge=torch.tensor([[src_sub], [dst_sub]], dtype=torch.long, device=X.edge_index.device),
        original_nodes=subset,
    )


def build_seal_subgraphs(
    X: Data,
    edge_index: Tensor,
    labels: Tensor,
    num_hops: int,
    max_z: int,
    use_node_numbering: bool,
    use_degree_features: bool,
) -> List[Data]:
    graphs: List[Data] = []
    edge_index_cpu = edge_index.detach().cpu()
    labels_cpu = labels.detach().cpu()

    for i in range(edge_index_cpu.size(1)):
        src = int(edge_index_cpu[0, i].item())
        dst = int(edge_index_cpu[1, i].item())
        y = float(labels_cpu[i].item())
        graphs.append(
            extract_seal_subgraph(
                X=X,
                src=src,
                dst=dst,
                label=y,
                num_hops=num_hops,
                max_z=max_z,
                use_node_numbering=use_node_numbering,
                use_degree_features=use_degree_features,
            )
        )

    return graphs


# =============================================================================
# SEAL model
# =============================================================================


class SEALSpatialLinkPredictor(nn.Module):
    """
    SEAL-style graph classifier for link prediction.

    Each forward pass receives a batch of enclosing subgraphs. The model embeds
    DRNL labels, concatenates them with spatial/node features, applies GCN layers,
    pools to a graph embedding, and predicts one logit per candidate edge.
    """

    def __init__(
        self,
        node_feature_dim: int,
        hidden_channels: int = 128,
        num_layers: int = 3,
        z_embedding_dim: int = 32,
        max_z: int = 100,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dropout = dropout
        self.z_embedding = nn.Embedding(max_z + 1, z_embedding_dim)

        in_channels = node_feature_dim + z_embedding_dim
        channels = [in_channels] + [hidden_channels] * num_layers
        self.convs = nn.ModuleList(
            [GCNConv(channels[i], channels[i + 1]) for i in range(num_layers)]
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, batch: Data) -> Tensor:
        z_emb = self.z_embedding(batch.z.long())
        x = torch.cat([batch.x.float(), z_emb], dim=-1)

        for conv in self.convs:
            x = conv(x, batch.edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        graph_emb = global_mean_pool(x, batch.batch)
        logits = self.classifier(graph_emb).view(-1)
        return logits


# =============================================================================
# Training / evaluation
# =============================================================================


def collate_one_pair(batch):
    assert len(batch) == 1
    return batch[0]


def train_one_epoch_seal(
    model: SEALSpatialLinkPredictor,
    loader,
    optimizer,
    device,
    neg_ratio: float,
    hard_negative_ratio: float,
    hard_negative_k: int,
    num_hops: int,
    max_z: int,
    seal_batch_size: int,
    use_node_numbering: bool,
    use_degree_features: bool,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for X, Y in loader:
        X = X.to(device)
        Y = Y.to(device)

        edge_index, labels = make_edge_labels(
            X,
            Y,
            neg_ratio=neg_ratio,
            hard_negative_ratio=hard_negative_ratio,
            hard_negative_k=hard_negative_k,
        )

        subgraphs = build_seal_subgraphs(
            X=X,
            edge_index=edge_index,
            labels=labels,
            num_hops=num_hops,
            max_z=max_z,
            use_node_numbering=use_node_numbering,
            use_degree_features=use_degree_features,
        )
        seal_loader = PyGDataLoader(subgraphs, batch_size=seal_batch_size, shuffle=True)

        for batch in seal_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = F.binary_cross_entropy_with_logits(logits, batch.y.view(-1))
            loss.backward()
            optimizer.step()

            n = batch.num_graphs
            total_loss += float(loss.item()) * n
            total_examples += n

    return total_loss / max(total_examples, 1)


@torch.no_grad()
def evaluate_seal(
    model: SEALSpatialLinkPredictor,
    dataset,
    device,
    neg_ratio: float,
    hard_negative_ratio: float,
    hard_negative_k: int,
    num_hops: int,
    max_z: int,
    seal_batch_size: int,
    use_node_numbering: bool,
    use_degree_features: bool,
) -> Dict[str, Optional[float]]:
    model.eval()

    all_probs = []
    all_labels = []
    losses = []

    for idx in range(len(dataset)):
        X, Y = dataset[idx]
        X = X.to(device)
        Y = Y.to(device)

        edge_index, labels = make_edge_labels(
            X,
            Y,
            neg_ratio=neg_ratio,
            hard_negative_ratio=hard_negative_ratio,
            hard_negative_k=hard_negative_k,
        )

        subgraphs = build_seal_subgraphs(
            X=X,
            edge_index=edge_index,
            labels=labels,
            num_hops=num_hops,
            max_z=max_z,
            use_node_numbering=use_node_numbering,
            use_degree_features=use_degree_features,
        )
        seal_loader = PyGDataLoader(subgraphs, batch_size=seal_batch_size, shuffle=False)

        graph_probs = []
        graph_labels = []
        for batch in seal_loader:
            batch = batch.to(device)
            logits = model(batch)
            loss = F.binary_cross_entropy_with_logits(logits, batch.y.view(-1))
            losses.append(float(loss.item()))
            graph_probs.append(torch.sigmoid(logits).cpu())
            graph_labels.append(batch.y.view(-1).cpu())

        all_probs.append(torch.cat(graph_probs))
        all_labels.append(torch.cat(graph_labels))

    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()

    metrics: Dict[str, Optional[float]] = {
        "loss": float(np.mean(losses)) if len(losses) > 0 else None,
        "auc": None,
        "ap": None,
    }

    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        metrics["auc"] = float(roc_auc_score(labels, probs))
        metrics["ap"] = float(average_precision_score(labels, probs))
    except Exception:
        pass

    return metrics


# =============================================================================
# SEAL inference and saving recovered graph
# =============================================================================


@torch.no_grad()
def score_candidate_edges_seal(
    model: SEALSpatialLinkPredictor,
    X: Data,
    candidate_edges: Tensor,
    num_hops: int,
    max_z: int,
    seal_batch_size: int,
    build_chunk_size: int,
    use_node_numbering: bool,
    use_degree_features: bool,
) -> Tensor:
    """Score candidate edges by extracting SEAL subgraphs in chunks."""
    model.eval()
    device = next(model.parameters()).device
    X = X.to(device)
    candidate_edges = candidate_edges.to(device)

    scores = []
    dummy_labels_device = torch.zeros(candidate_edges.size(1), dtype=torch.float32, device=device)

    for start in tqdm(range(0, candidate_edges.size(1), build_chunk_size), desc="SEAL inference chunks"):
        edge_chunk = candidate_edges[:, start:start + build_chunk_size]
        label_chunk = dummy_labels_device[start:start + build_chunk_size]
        subgraphs = build_seal_subgraphs(
            X=X,
            edge_index=edge_chunk,
            labels=label_chunk,
            num_hops=num_hops,
            max_z=max_z,
            use_node_numbering=use_node_numbering,
            use_degree_features=use_degree_features,
        )
        seal_loader = PyGDataLoader(subgraphs, batch_size=seal_batch_size, shuffle=False)

        for batch in seal_loader:
            batch = batch.to(device)
            logits = model(batch)
            scores.append(torch.sigmoid(logits).cpu())

    return torch.cat(scores, dim=0)


@torch.no_grad()
def predict_missing_edges_from_incomplete_graph_seal(
    model: SEALSpatialLinkPredictor,
    X: Data,
    threshold: float = 0.5,
    num_hops: int = 2,
    max_z: int = 100,
    seal_batch_size: int = 64,
    build_chunk_size: int = 2048,
    use_node_numbering: bool = True,
    use_degree_features: bool = True,
) -> Tuple[Data, Tensor, Tensor]:
    """Predict missing links from incomplete graph X with SEAL."""
    device = next(model.parameters()).device
    X = X.to(device)
    X.edge_index = make_undirected_no_self_loops(X.edge_index, X.num_nodes)

    candidate_edges = full_candidate_edges(X.num_nodes, device)
    candidate_edges = remove_observed_edges_from_candidates(
        candidate_edges=candidate_edges,
        observed_edges=X.edge_index,
        num_nodes=X.num_nodes,
    )

    scores = score_candidate_edges_seal(
        model=model,
        X=X,
        candidate_edges=candidate_edges,
        num_hops=num_hops,
        max_z=max_z,
        seal_batch_size=seal_batch_size,
        build_chunk_size=build_chunk_size,
        use_node_numbering=use_node_numbering,
        use_degree_features=use_degree_features,
    ).to(device)

    keep = scores >= threshold
    predicted_missing_edges = candidate_edges[:, keep]
    predicted_scores = scores[keep]

    recovered_edge_index = torch.cat([X.edge_index, predicted_missing_edges], dim=1)
    recovered_edge_index = make_undirected_no_self_loops(recovered_edge_index, X.num_nodes)

    recovered_graph = Data(
        x=None,
        pos=X.pos.detach().cpu(),
        edge_index=recovered_edge_index.detach().cpu(),
        num_nodes=X.num_nodes,
    )

    return recovered_graph, predicted_missing_edges.detach().cpu(), predicted_scores.detach().cpu()


def save_pyg_graph_as_vtp(graph: Data, out_file: str) -> None:
    out_file = str(out_file)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    points = graph.pos.detach().cpu().numpy()
    edge_index = graph.edge_index.detach().cpu()
    poly = pv.PolyData(points)

    if edge_index.numel() > 0:
        src = edge_index[0]
        dst = edge_index[1]
        keep = src < dst
        unique_edges = edge_index[:, keep].t().numpy().astype(np.int64)

        lines = np.empty((unique_edges.shape[0], 3), dtype=np.int64)
        lines[:, 0] = 2
        lines[:, 1:] = unique_edges
        poly.lines = lines.reshape(-1)

    poly.save(out_file)


@torch.no_grad()
def test_and_save_recovered_graphs_seal(
    model: SEALSpatialLinkPredictor,
    test_dataset: SpatialLinkPredictionDataset,
    output_dir: str,
    threshold: float,
    num_hops: int,
    max_z: int,
    seal_batch_size: int,
    build_chunk_size: int,
    use_node_numbering: bool,
    use_degree_features: bool,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    for idx in range(len(test_dataset)):
        X, Y = test_dataset[idx]
        recovered_graph, predicted_missing_edges, predicted_scores = predict_missing_edges_from_incomplete_graph_seal(
            model=model,
            X=X,
            threshold=threshold,
            num_hops=num_hops,
            max_z=max_z,
            seal_batch_size=seal_batch_size,
            build_chunk_size=build_chunk_size,
            use_node_numbering=use_node_numbering,
            use_degree_features=use_degree_features,
        )

        stem = Path(getattr(Y, "source_file", f"sample_{idx:04d}")).stem
        out_file = os.path.join(output_dir, f"{stem}_recovered_graph.vtp")
        save_pyg_graph_as_vtp(recovered_graph, out_file)

        print(
            f"Saved {out_file} | "
            f"nodes={recovered_graph.num_nodes} | "
            f"predicted_missing_edges={predicted_missing_edges.size(1)} | "
            f"saved_directed_edges={recovered_graph.edge_index.size(1)}"
        )


# =============================================================================
# Optional metric code from the original script
# =============================================================================


class ReconstructionMetricMediatorLite:
    def __init__(self, cfg, dataset):
        self.cfg = cfg
        self.dataset = dataset
        self.df_path = self.distance_field_path()

    def distance_field_path(self) -> str:
        base_dir = self.cfg.setup.GT_DISTANCE_FIELD_LOC
        grid_resolution = self.cfg.im_configs.training.num_points_per_axis_sampling
        return os.path.join(base_dir, "occupancy", f"resolution_{grid_resolution}")

    def compute_metrics(self, prediction_dir) -> Dict[str, float]:
        chamfer_dist_arr, iou_arr, cl_dice_arr = [], [], []
        metric = ClDiceMetric()
        prediction_files = glob.glob(os.path.join(prediction_dir, "*nii.gz"))

        for abs_filename in tqdm(prediction_files):
            filename = os.path.basename(abs_filename)
            chamfer_dist = compute_chamfer(
                np.load(os.path.join(self.distance_field_path(), filename.replace(".nii.gz", "_pc.npy"))),
                os.path.join(prediction_dir, filename.replace(".nii.gz", "_skeleton.vtp")),
            )
            chamfer_dist_arr.append(chamfer_dist)

            labels = nib.load(os.path.join(self.df_path, filename)).get_fdata()
            predicted_field = nib.load(os.path.join(prediction_dir, filename)).get_fdata()

            iou = iou_computation(labels.astype(bool), predicted_field.astype(bool))
            iou_arr.append(iou)

            cl_dice = metric(
                torch.from_numpy(labels).unsqueeze(0).unsqueeze(0),
                torch.from_numpy(predicted_field).unsqueeze(0).unsqueeze(0),
            )[0]
            if np.isnan(cl_dice):
                cl_dice = 0.0
            cl_dice_arr.append(cl_dice)

            print(
                f"\n{filename} => Chamfer Distance: {chamfer_dist:.6f}, "
                f"IoU: {iou:.6f}, ClDice: {cl_dice:.6f}",
                sep="",
            )

        return {
            "chamfer_dist": np.mean(chamfer_dist_arr).item(),
            "iou": np.mean(iou_arr).item(),
            "cl_dice": np.mean(cl_dice_arr).item(),
            "chamfer_dist_var": np.var(chamfer_dist_arr).item(),
            "iou_var": np.var(iou_arr).item(),
            "cl_dice_var": np.var(cl_dice_arr).item(),
        }


def compute_betti_metrics(prediction_dir):
    from implicit_fn_attempt.occ_to_graph.skeleton_to_graph import polydata_to_networkx
    from implicit_fn_attempt.im_metrics.compare_betti_characteristics_of_graph_and_seg import compute_betti_characteristics

    cfg.im_configs.training.num_points_per_axis_sampling = 256
    betti_0_error, betti_1_error = [], []

    for graph_vtp in glob.glob(os.path.join(prediction_dir, "*_recovered_graph.vtp")):
        G_pred = polydata_to_networkx(load_scaled_vtp(graph_vtp))
        gt_graph_path = os.path.basename(graph_vtp).replace("_recovered_graph.vtp", "_graph.vtp")
        G_gt = polydata_to_networkx(load_scaled_vtp(os.path.join(cfg.setup.ALL_CENTERLINES_PATH, gt_graph_path)))

        b0_gt, b1_gt = compute_betti_characteristics(G_gt)
        b0_pred, b1_pred = compute_betti_characteristics(G_pred)

        betti_1_error.append(abs(b1_gt - b1_pred))
        betti_0_error.append(abs(b0_gt - b0_pred))

        print(f"GT Betti:  b0={b0_gt}, b1={b1_gt}")
        print(f"Pred Betti: b0={b0_pred}, b1={b1_pred}")

    print(f"Mean Betti-1 error: {np.mean(betti_1_error):.4f}")
    print("Variance in Betti-1 error:", np.var(betti_1_error))
    print(f"Mean Betti-0 error: {np.mean(betti_0_error):.4f}")
    print("Variance in Betti-0 error:", np.var(betti_0_error))


# =============================================================================
# Main
# =============================================================================


def main(is_train: bool = True):
    # -------------------------------------------------------------------------
    # Hardcoded settings. Edit directly.
    # -------------------------------------------------------------------------
    SEED = 42

    EPOCHS = 100
    LR = 1e-3
    WEIGHT_DECAY = 1e-5
    NEG_RATIO = 1.0

    HARD_NEGATIVE_RATIO = 0.5
    HARD_NEGATIVE_K = 4

    DROP_PERCENT = 0.05
    DROP_K = 20
    MIN_KEEP = 0

    # SEAL-specific settings.
    SEAL_NUM_HOPS = 2
    SEAL_MAX_Z = 100
    SEAL_Z_EMBEDDING_DIM = 32
    SEAL_BATCH_SIZE = 64
    SEAL_BUILD_CHUNK_SIZE = 2048

    HIDDEN_CHANNELS = 128
    NUM_GNN_LAYERS = 3
    DROPOUT = 0.1

    USE_NODE_NUMBERING = True
    USE_DEGREE_FEATURES = True

    TEST_THRESHOLD = 0.5

    save_dir = "/shares/menze.dqbm.uzh/chinmay/model_output/vessel_mae/link_pred_ablations/seal_baseline"
    os.makedirs(save_dir, exist_ok=True)

    checkpoint_path = os.path.join(save_dir, "seal_spatial_link_predictor.pt")
    inference_samples_dir = os.path.join(save_dir, "predicted_test_graphs_seal")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    set_reproducibility(SEED)

    # -------------------------------------------------------------------------
    # Datasets
    # -------------------------------------------------------------------------
    train_dataset = SpatialLinkPredictionDataset(split="train", percent=DROP_PERCENT, k=DROP_K, base_seed=SEED, min_keep=MIN_KEEP)
    val_dataset = SpatialLinkPredictionDataset(split="val", percent=DROP_PERCENT, k=DROP_K, base_seed=SEED, min_keep=MIN_KEEP)
    test_dataset = SpatialLinkPredictionDataset(split="test", percent=DROP_PERCENT, k=DROP_K, base_seed=SEED, min_keep=MIN_KEEP)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_one_pair,
        num_workers=0,
        generator=loader_generator,
    )

    # Feature dimension matches make_node_features on an incomplete graph.
    example_X, _ = train_dataset[0]
    node_feature_dim = make_node_features(
        example_X,
        use_node_numbering=USE_NODE_NUMBERING,
        use_degree_features=USE_DEGREE_FEATURES,
    ).size(-1)

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    model = SEALSpatialLinkPredictor(
        node_feature_dim=node_feature_dim,
        hidden_channels=HIDDEN_CHANNELS,
        num_layers=NUM_GNN_LAYERS,
        z_embedding_dim=SEAL_Z_EMBEDDING_DIM,
        max_z=SEAL_MAX_Z,
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    if is_train:
        best_score = -float("inf")
        best_state = None

        for epoch in range(1, EPOCHS + 1):
            train_dataset.set_epoch(epoch)

            train_loss = train_one_epoch_seal(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                device=DEVICE,
                neg_ratio=NEG_RATIO,
                hard_negative_ratio=HARD_NEGATIVE_RATIO,
                hard_negative_k=HARD_NEGATIVE_K,
                num_hops=SEAL_NUM_HOPS,
                max_z=SEAL_MAX_Z,
                seal_batch_size=SEAL_BATCH_SIZE,
                use_node_numbering=USE_NODE_NUMBERING,
                use_degree_features=USE_DEGREE_FEATURES,
            )

            val_metrics = evaluate_seal(
                model=model,
                dataset=val_dataset,
                device=DEVICE,
                neg_ratio=NEG_RATIO,
                hard_negative_ratio=HARD_NEGATIVE_RATIO,
                hard_negative_k=HARD_NEGATIVE_K,
                num_hops=SEAL_NUM_HOPS,
                max_z=SEAL_MAX_Z,
                seal_batch_size=SEAL_BATCH_SIZE,
                use_node_numbering=USE_NODE_NUMBERING,
                use_degree_features=USE_DEGREE_FEATURES,
            )

            val_score = val_metrics["ap"] if val_metrics["ap"] is not None else -float(val_metrics["loss"] or 0.0)
            if val_score > best_score:
                best_score = float(val_score)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, checkpoint_path)

            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']} | "
                f"val_auc={val_metrics['auc']} | "
                f"val_ap={val_metrics['ap']}"
            )

        if best_state is not None:
            model.load_state_dict(best_state)
    else:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))

    # -------------------------------------------------------------------------
    # Test evaluation
    # -------------------------------------------------------------------------
    test_metrics = evaluate_seal(
        model=model,
        dataset=test_dataset,
        device=DEVICE,
        neg_ratio=NEG_RATIO,
        hard_negative_ratio=HARD_NEGATIVE_RATIO,
        hard_negative_k=HARD_NEGATIVE_K,
        num_hops=SEAL_NUM_HOPS,
        max_z=SEAL_MAX_Z,
        seal_batch_size=SEAL_BATCH_SIZE,
        use_node_numbering=USE_NODE_NUMBERING,
        use_degree_features=USE_DEGREE_FEATURES,
    )
    print("SEAL test metrics:", test_metrics)

    # -------------------------------------------------------------------------
    # Save recovered test graphs
    # -------------------------------------------------------------------------
    test_and_save_recovered_graphs_seal(
        model=model,
        test_dataset=test_dataset,
        output_dir=inference_samples_dir,
        threshold=TEST_THRESHOLD,
        num_hops=SEAL_NUM_HOPS,
        max_z=SEAL_MAX_Z,
        seal_batch_size=SEAL_BATCH_SIZE,
        build_chunk_size=SEAL_BUILD_CHUNK_SIZE,
        use_node_numbering=USE_NODE_NUMBERING,
        use_degree_features=USE_DEGREE_FEATURES,
    )

    compute_betti_metrics(prediction_dir=inference_samples_dir)


if __name__ == "__main__":
    main(is_train=True)
