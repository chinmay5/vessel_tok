"""
spatial_link_prediction_baseline.py

Clean baseline for inductive spatial GNN link prediction using PyTorch Geometric.

Training objective
------------------
For each complete graph Y:
    1. Dynamically create incomplete graph X by dropping a spatial KNN neighborhood.
    2. Encode only X.
    3. Predict missing edges: edges in Y that are absent from X.
    4. Use BCE loss with:
        positive edges = Y \ X
        negative edges = hard spatial non-edges of Y

Inference / test task
---------------------
For each test complete graph Y:
    1. Reproducibly create incomplete graph X.
    2. Encode only X.
    3. Score every absent node pair in X.
    4. Add edges whose probability >= TEST_THRESHOLD.
    5. Save recovered graph X + predicted missing edges as .vtp.
    6. Evaluate against Y.

No radius pruning. No top-k. No point-cloud-only test path.
"""

from __future__ import annotations

import glob
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Tuple, Dict

import numpy as np
import pyvista as pv
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch import Tensor
from torch.utils.data import Dataset, DataLoader

from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import (
    negative_sampling,
    remove_self_loops,
    subgraph,
    to_undirected,
)
from tqdm import tqdm

from diffusion_on_implicit_fn.flow_matching_model.patch_creation import drop_knn_neighborhood_single, _ensure_min_keep
from environment_setup import PROJECT_ROOT_DIR, load_config
from implicit_fn_attempt.im_ablations.compute_recons_metric_at_different_res import compute_chamfer, iou_computation
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp, get_segment_endpoints_and_kd_tree, \
    point_to_graph_distance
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
    """
    Convert edges to unique undirected upper-triangle form.

    Returns:
        edge_index: [2, E_unique], where edge_index[0] < edge_index[1]
    """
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

    return torch.stack(
        [edge_ids // num_nodes, edge_ids % num_nodes],
        dim=0,
    )


def mesh_to_pyg_data(mesh, source_file: str = "") -> Data:
    """
    Convert a scaled PyVista centerline mesh into a PyG graph.

    This baseline ignores radius and all other attributes.
    It uses only:
        - mesh.points as node coordinates
        - mesh.lines as edges

    data.x is None. The model uses data.pos as the node feature.
    """
    pos = torch.tensor(np.asarray(mesh.points), dtype=torch.float32)
    num_nodes = pos.size(0)

    lines = np.asarray(mesh.lines)
    if lines.size == 0:
        raise ValueError(f"No line cells found in {source_file}")

    # Assumes VTP line cells are repeated [2, u, v].
    if lines.size % 3 != 0:
        raise ValueError(
            f"Expected line-cell format [2, u, v] repeated. "
            f"Got flat lines array length {lines.size} in {source_file}."
        )

    lines = lines.reshape(-1, 3)
    if not np.all(lines[:, 0] == 2):
        raise ValueError(f"This loader expects 2-point line cells in {source_file}.")

    edge_index_e2 = torch.tensor(lines[:, 1:], dtype=torch.long)  # [E, 2]
    edge_index = edge_index_e2.t().contiguous()                   # [2, E]
    edge_index = make_undirected_no_self_loops(edge_index, num_nodes)

    data = Data(x=None, pos=pos, edge_index=edge_index, num_nodes=num_nodes)
    data.source_file = source_file
    return data


def load_vtp_as_pyg(filename: str) -> Data:
    """
    Load a complete graph from cfg.setup.ALL_CENTERLINES_PATH using basename.
    """
    basename = os.path.basename(filename)
    mesh = load_scaled_vtp(os.path.join(cfg.setup.ALL_CENTERLINES_PATH, basename))
    return mesh_to_pyg_data(mesh, source_file=basename)


def full_candidate_edges(num_nodes: int, device: torch.device) -> Tensor:
    """
    Full upper-triangle candidate adjacency.

    Returns each unordered node pair once:
        shape [2, N * (N - 1) / 2]
    """
    node_ids = torch.arange(num_nodes, device=device)
    return torch.combinations(node_ids, r=2).t().contiguous()


def remove_observed_edges_from_candidates(
    candidate_edges: Tensor,
    observed_edges: Tensor,
    num_nodes: int,
) -> Tensor:
    """
    Remove edges already present in X from the candidate set.

    candidate_edges should contain unique upper-triangle edges.
    observed_edges may be directed/undirected.
    """
    observed_edges = canonical_undirected_edges(observed_edges, num_nodes)

    obs_ids = observed_edges[0] * num_nodes + observed_edges[1]
    cand_ids = candidate_edges[0] * num_nodes + candidate_edges[1]

    return candidate_edges[:, ~torch.isin(cand_ids, obs_ids)]


# =============================================================================
# Dataset
# =============================================================================


class SpatialLinkPredictionDataset(Dataset):
    """
    train / val / test all load complete graphs.

    Each __getitem__ returns:
        X: incomplete graph, generated dynamically from Y
        Y: complete graph

    Reproducibility:
        - val/test corruption is fixed per index.
        - train corruption changes per epoch but is reproducible across runs.
    """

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

        # We shall stick with only the ATM dataset for this baseline, to focus on the core link prediction task.
        print(f"original length of {split} dataset: {len(self.data)}")
        self.data = [x for x in self.data if "ATM" in x]
        print(f"After filtering for only ATM samples, length of dataset: {len(self.data)}")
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
        """
        Create incomplete graph X from complete graph Y.

        drop_knn_neighborhood_single gives a node keep_mask.
        subgraph keeps only edges whose endpoints are kept.

        relabel_nodes=False is critical:
            X and Y keep the same node IDs.
        """
        seed = self.base_seed + idx
        if self.split == "train":
            seed = self.base_seed + self.epoch * len(self) + idx

        # The imported drop function uses torch.randperm internally.
        # fork_rng makes the corruption deterministic for this sample without
        # permanently disturbing the outer RNG state.
        if Y.pos.is_cuda:
            devices = [Y.pos.device.index]
        else:
            devices = []

        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if Y.pos.is_cuda:
                torch.cuda.manual_seed_all(seed)

            _, keep_mask = drop_knn_neighborhood_single(
                point_cloud=Y.pos[:, :3],
                percent=self.percent,
                k=self.k,
            )
            keep_mask = _ensure_min_keep(keep_mask, min_keep=self.min_keep)

        edge_index_x, _ = subgraph(
            subset=keep_mask,
            edge_index=Y.edge_index,
            relabel_nodes=False,
            num_nodes=Y.num_nodes,
            return_edge_mask=False,
        )

        edge_index_x = make_undirected_no_self_loops(edge_index_x, Y.num_nodes)

        X = Data(
            x=None,
            pos=Y.pos,
            edge_index=edge_index_x,
            num_nodes=Y.num_nodes,
        )
        X.source_file = getattr(Y, "source_file", "")
        X.keep_mask = keep_mask
        return X


# =============================================================================
# Model
# =============================================================================


class SpatialGraphSAGEEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.dropout = dropout

        channels = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.convs = nn.ModuleList(
            [SAGEConv(channels[i], channels[i + 1]) for i in range(num_layers)]
        )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for layer_idx, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if layer_idx < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class SpatialGraphSAGELinkPredictor(nn.Module):
    """
    GraphSAGE encoder + spatial edge MLP decoder.

    Node input:
        xyz coordinates only.

    Edge decoder input for candidate edge i-j:
        z_i, z_j, |z_i - z_j|, z_i * z_j,
        pos_i - pos_j, |pos_i - pos_j|, ||pos_i - pos_j||
    """

    def __init__(
        self,
        hidden_channels: int = 128,
        node_emb_channels: int = 128,
        num_layers: int = 3,
        decoder_hidden_channels: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = SpatialGraphSAGEEncoder(
            in_channels=3,
            hidden_channels=hidden_channels,
            out_channels=node_emb_channels,
            num_layers=num_layers,
            dropout=dropout,
        )

        edge_feature_dim = 4 * node_emb_channels + 3 + 3 + 1

        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_feature_dim, decoder_hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(decoder_hidden_channels, decoder_hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(decoder_hidden_channels, 1),
        )

    def encode(self, X: Data) -> Tensor:
        return self.encoder(X.pos, X.edge_index)

    def score_edges(
        self,
        X: Data,
        edge_index: Tensor,
        chunk_size: Optional[int] = None,
    ) -> Tensor:
        z = self.encode(X)

        if chunk_size is None:
            return self._score_edges_from_embeddings(z, X.pos, edge_index)

        logits = []
        for start in range(0, edge_index.size(1), chunk_size):
            edge_chunk = edge_index[:, start:start + chunk_size]
            logits.append(self._score_edges_from_embeddings(z, X.pos, edge_chunk))

        return torch.cat(logits, dim=0)

    def _score_edges_from_embeddings(self, z: Tensor, pos: Tensor, edge_index: Tensor) -> Tensor:
        src = edge_index[0]
        dst = edge_index[1]

        z_src = z[src]
        z_dst = z[dst]

        p_src = pos[src]
        p_dst = pos[dst]

        delta = p_src - p_dst
        dist = torch.linalg.norm(delta, dim=-1, keepdim=True)

        edge_features = torch.cat(
            [
                z_src,
                z_dst,
                (z_src - z_dst).abs(),
                z_src * z_dst,
                delta,
                delta.abs(),
                dist,
            ],
            dim=-1,
        )

        return self.edge_mlp(edge_features).view(-1)


# =============================================================================
# Training labels and hard negatives
# =============================================================================


def edges_in_y_not_x(X: Data, Y: Data) -> Tensor:
    """
    Positive edges are complete graph edges missing from X.

    Returns canonical unique undirected edges [2, E_pos].
    """
    num_nodes = Y.num_nodes

    x_edges = canonical_undirected_edges(X.edge_index, num_nodes)
    y_edges = canonical_undirected_edges(Y.edge_index, num_nodes)

    x_ids = x_edges[0] * num_nodes + x_edges[1]
    y_ids = y_edges[0] * num_nodes + y_edges[1]

    missing_mask = ~torch.isin(y_ids, x_ids)
    pos_edges = y_edges[:, missing_mask]

    if pos_edges.size(1) == 0:
        raise RuntimeError(
            "No positive missing edges found. The corruption produced X with no removed edges."
        )

    return pos_edges


def sample_knn_hard_negatives(
    pos: Tensor,
    y_edge_index: Tensor,
    num_neg_samples: int,
    k: int = 20,
) -> Tensor:
    """
    Sample hard negatives as spatially local non-edges.

    A hard negative is:
        - among the k nearest spatial neighbors
        - but NOT an edge in the complete graph Y

    Args:
        pos: [N, 3]
        y_edge_index: complete graph edges [2, E]
        num_neg_samples: number of negative edges to return
        k: spatial nearest-neighbor count

    Returns:
        neg_edges: [2, num_neg_samples]
    """
    device = pos.device
    num_nodes = pos.size(0)

    if num_nodes <= 1:
        raise RuntimeError("Cannot sample negatives from graph with <= 1 node.")

    k = min(k, num_nodes - 1)

    # Pairwise distances. O(N^2). This matches the full-adjacency baseline.
    dists = torch.cdist(pos[:, :3], pos[:, :3])
    dists.fill_diagonal_(float("inf"))

    knn_idx = torch.topk(
        dists,
        k=k,
        largest=False,
        dim=1,
    ).indices  # [N, k]

    src = torch.arange(num_nodes, device=device).view(-1, 1).expand_as(knn_idx)
    dst = knn_idx

    candidate_edges = torch.stack(
        [src.reshape(-1), dst.reshape(-1)],
        dim=0,
    )  # [2, N*k]

    candidate_edges = canonical_undirected_edges(candidate_edges, num_nodes)
    y_edges = canonical_undirected_edges(y_edge_index, num_nodes)

    candidate_ids = candidate_edges[0] * num_nodes + candidate_edges[1]
    y_ids = y_edges[0] * num_nodes + y_edges[1]

    hard_ids = candidate_ids[~torch.isin(candidate_ids, y_ids)]

    if hard_ids.numel() == 0:
        raise RuntimeError(
            f"No kNN hard negatives found with k={k}. Increase HARD_NEGATIVE_K."
        )

    # Sample with replacement if needed.
    if hard_ids.numel() >= num_neg_samples:
        perm = torch.randperm(hard_ids.numel(), device=device)
        chosen = hard_ids[perm[:num_neg_samples]]
    else:
        rand_idx = torch.randint(
            low=0,
            high=hard_ids.numel(),
            size=(num_neg_samples,),
            device=device,
        )
        chosen = hard_ids[rand_idx]

    neg_edges = torch.stack(
        [chosen // num_nodes, chosen % num_nodes],
        dim=0,
    )

    return neg_edges


def sample_random_negatives(
    Y: Data,
    num_neg_samples: int,
) -> Tensor:
    """
    Sample standard random non-edges of complete graph Y.

    Returned edges are canonical unique undirected edges.
    """
    if num_neg_samples <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=Y.edge_index.device)

    # Oversample because canonicalization can remove duplicates.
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
    rand_idx = torch.randint(
        low=0,
        high=ids.numel(),
        size=(num_neg_samples,),
        device=ids.device,
    )
    chosen = ids[rand_idx]

    return torch.stack(
        [chosen // Y.num_nodes, chosen % Y.num_nodes],
        dim=0,
    )


def sample_mixed_negatives(
    Y: Data,
    num_neg_samples: int,
    hard_negative_ratio: float = 0.7,
    hard_negative_k: int = 20,
) -> Tensor:
    """
    Mix kNN hard negatives with standard random negatives.

    hard_negative_ratio = 1.0:
        only kNN hard negatives

    hard_negative_ratio = 0.7:
        70% kNN hard negatives, 30% random non-edges
    """
    hard_negative_ratio = float(hard_negative_ratio)
    hard_negative_ratio = max(0.0, min(1.0, hard_negative_ratio))

    num_hard = int(round(num_neg_samples * hard_negative_ratio))
    num_random = num_neg_samples - num_hard

    neg_parts = []

    if num_hard > 0:
        hard_neg_edges = sample_knn_hard_negatives(
            pos=Y.pos,
            y_edge_index=Y.edge_index,
            num_neg_samples=num_hard,
            k=hard_negative_k,
        )
        neg_parts.append(hard_neg_edges)

    if num_random > 0:
        random_neg_edges = sample_random_negatives(
            Y=Y,
            num_neg_samples=num_random,
        )
        neg_parts.append(random_neg_edges)

    neg_edges = torch.cat(neg_parts, dim=1)
    neg_edges = canonical_undirected_edges(neg_edges, Y.num_nodes)

    # Ensure exact requested count.
    if neg_edges.size(1) >= num_neg_samples:
        perm = torch.randperm(neg_edges.size(1), device=neg_edges.device)
        neg_edges = neg_edges[:, perm[:num_neg_samples]]
    else:
        ids = neg_edges[0] * Y.num_nodes + neg_edges[1]
        rand_idx = torch.randint(
            low=0,
            high=ids.numel(),
            size=(num_neg_samples,),
            device=ids.device,
        )
        chosen = ids[rand_idx]
        neg_edges = torch.stack(
            [chosen // Y.num_nodes, chosen % Y.num_nodes],
            dim=0,
        )

    return neg_edges


def make_edge_labels(
    X: Data,
    Y: Data,
    neg_ratio: float = 1.0,
    hard_negative_ratio: float = 0.7,
    hard_negative_k: int = 20,
) -> Tuple[Tensor, Tensor]:
    """
    Build link prediction labels.

    Positive:
        edges in Y but absent from X.

    Negative:
        spatially hard non-edges of Y, optionally mixed with random non-edges.
    """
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
# Training / evaluation
# =============================================================================


def collate_one_pair(batch):
    assert len(batch) == 1
    return batch[0]


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    neg_ratio,
    hard_negative_ratio,
    hard_negative_k,
) -> float:
    model.train()
    total_loss = 0.0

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

        optimizer.zero_grad(set_to_none=True)
        logits = model.score_edges(X, edge_index)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(
    model,
    dataset,
    device,
    neg_ratio,
    hard_negative_ratio,
    hard_negative_k,
) -> dict:
    """
    Evaluate missing-link prediction using Y as ground truth.

    Note:
        This evaluates on sampled negatives, not the full all-pairs adjacency.
        The sampled negatives are the same hard-negative strategy as training.
    """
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

        logits = model.score_edges(X, edge_index)
        loss = F.binary_cross_entropy_with_logits(logits, labels)

        losses.append(float(loss.item()))
        all_probs.append(torch.sigmoid(logits).detach().cpu())
        all_labels.append(labels.detach().cpu())

    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()

    metrics = {
        "loss": float(np.mean(losses)),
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
# Inference and saving recovered graph
# =============================================================================


@torch.no_grad()
def predict_missing_edges_from_incomplete_graph(
    model: SpatialGraphSAGELinkPredictor,
    X: Data,
    threshold: float = 0.5,
    score_chunk_size: int = 200_000,
) -> Tuple[Data, Tensor, Tensor]:
    """
    Predict missing links from incomplete graph X.

    Candidate set:
        all node pairs not already present in X.

    Selection:
        add candidate edge if sigmoid(score) >= threshold.

    Returns:
        recovered_graph:
            graph with original X edges plus predicted missing edges.
        predicted_missing_edges:
            unique undirected predicted edges, shape [2, M].
        predicted_scores:
            probabilities for predicted_missing_edges, shape [M].
    """
    model.eval()
    device = next(model.parameters()).device

    X = X.to(device)
    X.edge_index = make_undirected_no_self_loops(X.edge_index, X.num_nodes)

    candidate_edges = full_candidate_edges(X.num_nodes, device)
    candidate_edges = remove_observed_edges_from_candidates(
        candidate_edges=candidate_edges,
        observed_edges=X.edge_index,
        num_nodes=X.num_nodes,
    )

    logits = model.score_edges(X, candidate_edges, chunk_size=score_chunk_size)
    scores = torch.sigmoid(logits)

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

    return (
        recovered_graph,
        predicted_missing_edges.detach().cpu(),
        predicted_scores.detach().cpu(),
    )


def save_pyg_graph_as_vtp(graph: Data, out_file: str) -> None:
    """
    Save PyG graph as VTP PolyData.

    PyG edge_index is undirected and may contain both i->j and j->i.
    VTP lines are saved once per undirected edge.
    """
    out_file = str(out_file)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    points = graph.pos.detach().cpu().numpy()
    edge_index = graph.edge_index.detach().cpu()

    poly = pv.PolyData(points)

    if edge_index.numel() > 0:
        src = edge_index[0]
        dst = edge_index[1]
        keep = src < dst
        unique_edges = edge_index[:, keep].t().numpy().astype(np.int64)  # [E, 2]

        lines = np.empty((unique_edges.shape[0], 3), dtype=np.int64)
        lines[:, 0] = 2
        lines[:, 1:] = unique_edges
        poly.lines = lines.reshape(-1)

    poly.save(out_file)


@torch.no_grad()
def test_and_save_recovered_graphs(
    model: SpatialGraphSAGELinkPredictor,
    test_dataset: SpatialLinkPredictionDataset,
    output_dir: str,
    threshold: float,
    score_chunk_size: int,
) -> None:
    """
    For each test sample:
        X, Y = test_dataset[i]
        predict missing edges from X
        save X + predicted edges as .vtp
    """
    os.makedirs(output_dir, exist_ok=True)

    for idx in range(len(test_dataset)):
        X, Y = test_dataset[idx]

        recovered_graph, predicted_missing_edges, predicted_scores = predict_missing_edges_from_incomplete_graph(
            model=model,
            X=X,
            threshold=threshold,
            score_chunk_size=score_chunk_size,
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
# Metric computation code
# =============================================================================
from implicit_fn_attempt.im_metrics.cl_dice import ClDiceMetric
import nibabel as nib
from implicit_fn_attempt.im_dataset.dataset_factory import create_dataloaders
from skimage.morphology import skeletonize

class ReconstructionMetricMediatorLite:
    def __init__(self, cfg, dataset):
        self.cfg = cfg
        self.dataset = dataset
        self.df_path = self.distance_field_path()

    def distance_field_path(self) -> str:
        base_dir = self.cfg.setup.GT_DISTANCE_FIELD_LOC
        grid_resolution = self.cfg.im_configs.training.num_points_per_axis_sampling
        df_path = os.path.join(base_dir, "occupancy", f"resolution_{grid_resolution}")
        return df_path

    def compute_metrics(self, prediction_dir) -> Dict[str, float]:
        chamfer_dist_arr, iou_arr, cl_dice_arr = [], [], []
        metric = ClDiceMetric()
        # Now, we start the computation process
        # Check if the distance field exists and if it contains all the required files
        prediction_files = glob.glob(os.path.join(prediction_dir, "*nii.gz"))
        for abs_filename in tqdm(prediction_files):
            filename = os.path.basename(abs_filename)  # Get the filename to compare
            chamfer_dist = compute_chamfer(
                np.load(os.path.join(self.distance_field_path(), filename.replace(".nii.gz", "_pc.npy"))),
                os.path.join(
                    prediction_dir,
                    filename.replace(".nii.gz", "_skeleton.vtp")
                )
            )
            chamfer_dist_arr.append(chamfer_dist)
            # We load the "labels" that have been pre-computed
            labels = nib.load(os.path.join(self.df_path, filename)).get_fdata()
            # iou computation
            predicted_field = nib.load(
                os.path.join(prediction_dir, filename)).get_fdata()
            # We check if it is occupancy or distance field
            iou = iou_computation(labels.astype(bool), predicted_field.astype(bool))
            iou_arr.append(iou)
            # cl-dice computation
            cl_dice = metric(
                torch.from_numpy(labels).unsqueeze(0).unsqueeze(0),
                # Add batch and channel dimensions
                torch.from_numpy(predicted_field).unsqueeze(0).unsqueeze(0)
            )[0]

            if np.isnan(cl_dice):
                cl_dice = 0.0

            cl_dice_arr.append(cl_dice)
            # Let us print the results
            print(f"\n{filename} => Chamfer Distance: {chamfer_dist:.6f}, IoU: {iou:.6f}, ClDice: {cl_dice:.6f}", sep="")
        # Aggregate the results
        chamfer_dist_mean, iou_mean, cl_dice_mean = np.mean(chamfer_dist_arr), np.mean(iou_arr), np.mean(cl_dice_arr)
        # Let us also include the variance
        chamfer_dist_var, iou_var, cl_dice_var = np.var(chamfer_dist_arr), np.var(iou_arr), np.var(cl_dice_arr)
        result_dict = {
            "chamfer_dist": chamfer_dist_mean.item(),
            "iou": iou_mean.item(),
            "cl_dice": cl_dice_mean.item(),
            "chamfer_dist_var": chamfer_dist_var.item(),
            "iou_var": iou_var.item(),
            "cl_dice_var": cl_dice_var.item()
        }
        return result_dict



def compute_infill_metrics(save_dir):

    class CenterlineToOccupancyFieldCreator:
        def __init__(self, cfg, save_dir):
            self.cfg = cfg
            self.save_dir = save_dir
            self.grid_resolution = cfg.im_configs.training.num_points_per_axis_sampling
            self.occupancy_threshold = self.cfg.im_configs.training.occupancy_radius 
            self.check_field_exists_or_make()

        def check_field_exists_or_make(self):
            if os.path.exists(save_dir) and len(glob.glob(os.path.join(save_dir, "*.nii.gz"))) > 0:
                print(f"Occupancy field already exists at {save_dir}. Reusing the existing field.")
                return
            self._build_field()

        def _build_field(self):
            print("Converting the graph into occupancy field...")

            # --- grid setup ---
            xs = np.linspace(-1, 1, self.grid_resolution, dtype=np.float32)
            ys = np.linspace(-1, 1, self.grid_resolution, dtype=np.float32)
            zs = np.linspace(-1, 1, self.grid_resolution, dtype=np.float32)
            n = self.grid_resolution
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

            all_vtp_files = glob.glob(os.path.join(self.save_dir, "*.vtp"))
            for vtp_file in tqdm(all_vtp_files):
                # Per-sample geometry (compact dtypes)
                # The values are not present. We need to load them explicitly
                graph = load_scaled_vtp(vtp_file)
                P0, P1, tree_segs = get_segment_endpoints_and_kd_tree(mesh=graph)
                kd_tree = cKDTree(graph.points)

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
                # We need to change the filenames a bit
                # AIIB2023_AIIB23_30_graph_recovered_graph.vtp
                vtp_file = vtp_file.replace("_recovered_graph.vtp", ".vtp")
                nib.save(img, vtp_file.replace(".vtp", ".nii.gz"))
                # We can also create the skeleton files.
                binary_prediction = labels_3d > 0.5
                l, h, w = binary_prediction.shape[0: 3]
                dx, dy, dz = 1 / l, 1 / h, 1 / w

                skel = skeletonize(binary_prediction)
                skeleton_coords = np.argwhere(skel)
                skeleton_coords = skeleton_coords * np.array([dx, dy, dz])[None, :] + np.array([-1, -1, -1])[None,
                                                                                      :]
                skeleton_pv = pv.PolyData(skeleton_coords)
                skeleton_pv.save(os.path.join(self.save_dir, os.path.basename(vtp_file).replace(".vtp", "_skeleton.vtp")))

    ########################################################################################
    # We create the fields
    # No need to load the whole dataset in memory.
    cfg.im_configs.training.is_baseline = False
    cfg.im_configs.training.use_precomputed_gt_distance = False
    cfg.im_configs.training.num_points_per_axis_sampling = 256
    CenterlineToOccupancyFieldCreator(cfg=cfg, save_dir=save_dir)

    print("Loading ATM test dataset for metric computation.")
    cfg.im_configs.dataset.dataset_type = "combined"
    _, _, test_loader, _ = create_dataloaders(batch_size=1, cfg=cfg, is_eval=True)
    test_loader.dataset.data = [x for x in test_loader.dataset.data if "ATM" in x]
    print("Test set size after filtering to ATM dataset:", len(test_loader.dataset.data))
    print("-----------------------------------------------")
    print("Running the metric mediator on the predicted fields...")
    test_metric_mediator = ReconstructionMetricMediatorLite(cfg=cfg, dataset=test_loader.dataset)
    metric_dict = test_metric_mediator.compute_metrics(prediction_dir=save_dir)
    print("Test metrics:")
    for k, v in metric_dict.items():
        print(f"{k}: {v}")


def compute_betti_metrics(prediction_dir):
    from implicit_fn_attempt.occ_to_graph.skeleton_to_graph import polydata_to_networkx
    from implicit_fn_attempt.im_metrics.compare_betti_characteristics_of_graph_and_seg import \
        compute_betti_characteristics
    cfg.im_configs.training.num_points_per_axis_sampling = 256
    # GT path
    base_dir = cfg.setup.GT_DISTANCE_FIELD_LOC
    grid_resolution = cfg.im_configs.training.num_points_per_axis_sampling
    df_path = os.path.join(base_dir, "occupancy", f"resolution_{grid_resolution}")
    # List to load all the betti differences
    betti_0_error, betti_1_error = [], []
    for files in glob.glob(os.path.join(prediction_dir, "*nii.gz")):
        graph_vtp = files.replace(".nii.gz", "_recovered_graph.vtp")
        # Now, we load the graph and then compute betti differences
        G_pred = polydata_to_networkx(load_scaled_vtp(graph_vtp))
        gt_graph_path = os.path.basename(files).replace(".nii.gz", ".vtp")
        G_gt = polydata_to_networkx(load_scaled_vtp(os.path.join(cfg.setup.ALL_CENTERLINES_PATH, gt_graph_path)))

        b0_gt, b1_gt = compute_betti_characteristics(G_gt)
        b0_pred, b1_pred = compute_betti_characteristics(G_pred)
        betti_1_error.append(abs(b1_gt - b1_pred))
        betti_0_error.append(abs(b0_gt - b0_pred))
        print(f"GT Betti:  b0={b0_gt}, b1={b1_gt}")
        print(f"Pred Betti: b0={b0_pred}, b1={b1_pred}")

    # Now, we compute the mean and std dev of errors.
    print(f"Mean Betti-1 error: {np.mean(betti_1_error):.4f}")
    print("Variance in Betti-1 error:", np.var(betti_1_error))
    print(f"Mean Betti-0 error: {np.mean(betti_0_error):.4f}")
    print("Variance in Betti-0 error:", np.var(betti_0_error))


# =============================================================================
# Main
# =============================================================================

def main():
    # -------------------------------------------------------------------------
    # Hardcoded settings. Edit directly.
    # -------------------------------------------------------------------------
    SEED = 42

    EPOCHS = 100
    LR = 1e-3
    WEIGHT_DECAY = 1e-5
    NEG_RATIO = 1.0

    # Hard negatives.
    HARD_NEGATIVE_RATIO = 0.5
    HARD_NEGATIVE_K = 4

    DROP_PERCENT = 0.05
    DROP_K = 20
    MIN_KEEP = 0

    HIDDEN_CHANNELS = 128
    NODE_EMB_CHANNELS = 128
    NUM_GNN_LAYERS = 3
    DECODER_HIDDEN_CHANNELS = 256
    DROPOUT = 0.1

    TEST_THRESHOLD = 0.5
    SCORE_CHUNK_SIZE = 200_000

    save_dir = "/shares/menze.dqbm.uzh/chinmay/model_output/vessel_mae/link_pred_ablations/gnn_baseline"
    os.makedirs(save_dir, exist_ok=True)

    checkpoint_path = os.path.join(save_dir, "spatial_graphsage_link_predictor.pt")
    inference_samples_dir = os.path.join(save_dir, "predicted_test_graphs")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    set_reproducibility(SEED)

    # -------------------------------------------------------------------------
    # Datasets
    # -------------------------------------------------------------------------
    train_dataset = SpatialLinkPredictionDataset(
        split="train",
        percent=DROP_PERCENT,
        k=DROP_K,
        base_seed=SEED,
        min_keep=MIN_KEEP,
    )

    val_dataset = SpatialLinkPredictionDataset(
        split="val",
        percent=DROP_PERCENT,
        k=DROP_K,
        base_seed=SEED,
        min_keep=MIN_KEEP,
    )

    test_dataset = SpatialLinkPredictionDataset(
        split="test",
        percent=DROP_PERCENT,
        k=DROP_K,
        base_seed=SEED,
        min_keep=MIN_KEEP,
    )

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

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    model = SpatialGraphSAGELinkPredictor(
        hidden_channels=HIDDEN_CHANNELS,
        node_emb_channels=NODE_EMB_CHANNELS,
        num_layers=NUM_GNN_LAYERS,
        decoder_hidden_channels=DECODER_HIDDEN_CHANNELS,
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------
    #best_score = -float("inf")
    #best_state = None

    #for epoch in range(1, EPOCHS + 1):
    #    train_dataset.set_epoch(epoch)

    #    train_loss = train_one_epoch(
    #        model=model,
    #        loader=train_loader,
    #        optimizer=optimizer,
    #        device=DEVICE,
    #        neg_ratio=NEG_RATIO,
    #        hard_negative_ratio=HARD_NEGATIVE_RATIO,
    #        hard_negative_k=HARD_NEGATIVE_K,
    #    )

    #    val_metrics = evaluate(
    #        model=model,
    #        dataset=val_dataset,
    #        device=DEVICE,
    #        neg_ratio=NEG_RATIO,
    #        hard_negative_ratio=HARD_NEGATIVE_RATIO,
    #        hard_negative_k=HARD_NEGATIVE_K,
    #    )

    #    val_score = val_metrics["ap"] if val_metrics["ap"] is not None else -val_metrics["loss"]

    #    if val_score > best_score:
    #        best_score = float(val_score)
    #        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    #        torch.save(best_state, checkpoint_path)

    #    print(
    #        f"Epoch {epoch:03d} | "
    #        f"train_loss={train_loss:.4f} | "
    #        f"val_loss={val_metrics['loss']:.4f} | "
    #        f"val_auc={val_metrics['auc']} | "
    #        f"val_ap={val_metrics['ap']}"
    #    )

    #if best_state is not None:
    #    model.load_state_dict(best_state)

    # -------------------------------------------------------------------------
    # Test evaluation
    # -------------------------------------------------------------------------
    #test_metrics = evaluate(
    #    model=model,
    #    dataset=test_dataset,
    #    device=DEVICE,
    #    neg_ratio=NEG_RATIO,
    #    hard_negative_ratio=HARD_NEGATIVE_RATIO,
    #    hard_negative_k=HARD_NEGATIVE_K,
    #)
    #print("Test metrics:", test_metrics)

    # -------------------------------------------------------------------------
    # Save recovered test graphs
    # -------------------------------------------------------------------------
    #test_and_save_recovered_graphs(
    #    model=model,
    #    test_dataset=test_dataset,
    #    output_dir=inference_samples_dir,
    #    threshold=TEST_THRESHOLD,
    #    score_chunk_size=SCORE_CHUNK_SIZE,
    #)
    # compute_infill_metrics(save_dir=inference_samples_dir)
    compute_betti_metrics(prediction_dir=inference_samples_dir)

if __name__ == "__main__":
    main()
