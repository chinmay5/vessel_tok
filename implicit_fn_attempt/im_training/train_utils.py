import re

import numpy as np
import random

import os

import math
from omegaconf import OmegaConf

from typing import Tuple, Dict

import torch
from torch import nn

from environment_setup import load_config
from implicit_fn_attempt.im_dataset.sampling_utils import grid_sampling
from utils.dataset_utils import get_expanded_dataset_name


def compute_accuracy(cfg, outputs: torch.Tensor, labels: torch.Tensor, threshold: float) -> float:
    """
    Computes the accuracy and IoU for the given outputs and labels.
    :param outputs:
    :param labels:
    :param threhold: 0 since we are working with logits
    :return:
    """
    pred = outputs > threshold
    accuracy = (pred == labels).to(torch.float).mean()
    return accuracy


class Criterion(nn.Module):
    def __init__(self, cfg):
        super(Criterion, self).__init__()
        self.kl_weight = 1e-3
        self.cfg = cfg

    def forward(self, pred_dict: Dict[str, torch.Tensor], target_dict: Dict[str, torch.Tensor]) -> float:
        """
        Computes the loss and for the given predictions and targets.
        :param pred_dict: Predictions from the model
        :param target_dict: Ground truth labels
        :return: Tuple of loss and accuracy
        """
        raise NotImplementedError()


class OccupancyCriterion(Criterion):
    """
    Occupancy Loss
    """

    def __init__(self, cfg):
        super(OccupancyCriterion, self).__init__(cfg=cfg)
        self.num_surface_points = load_config().im_configs.dataset.num_surface_points
        self.loss_fn = nn.BCEWithLogitsLoss()


    def forward(self,  pred_dict: Dict[str, torch.Tensor], target_dict: Dict[str, torch.Tensor]) -> float:
        pred = pred_dict['x_hat']
        target = target_dict['target']
        kl = pred_dict.get('kl', None)
        # surface_points, surface_labels = pred[:, :self.num_surface_points], target[:, :self.num_surface_points]
        # off_surface_points, off_surface_labels = pred[:, self.num_surface_points:], target[:, self.num_surface_points:]
        #TODO: Maybe this needs to be checked since the paper uses a factor of 0.1 for off surface points
        occupancy_loss = self.loss_fn(pred, target)
        if kl is not None:
            loss_kl = torch.sum(kl) / kl.shape[0]
            occupancy_loss = occupancy_loss + self.kl_weight * loss_kl
        return occupancy_loss


def adjust_learning_rate(lr, optimizer, epoch, warmup_epochs, min_lr, epochs):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < warmup_epochs:
        lr = lr * epoch / warmup_epochs
    else:
        lr = min_lr + (lr - min_lr) * 0.5 * \
             (1. + math.cos(math.pi * (epoch - warmup_epochs) / (
                         epochs - warmup_epochs)))
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:  # Kept here just for reference. Only the else condition will be used.
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr
    return lr



# Fast distance computation
def point_to_graph_distance_torch_masked_batched(pts: torch.Tensor,
                                                 vertices: torch.Tensor,
                                                 vertex_mask: torch.BoolTensor,
                                                 P0: torch.Tensor,
                                                 P1: torch.Tensor,
                                                 midpoints: torch.Tensor,
                                                 segment_mask: torch.BoolTensor,
                                                 k: int = 10) -> torch.Tensor:
    """
    Batched GPU‐accelerated distance from each query to graph, ignoring padded
    vertices and segments. Supports pts shape (B, M, 3), vertices (B, N, 3),
    P0, P1, midpoints (B, E, 3), and corresponding masks (B, N) & (B, E).

    Args:
        pts          (B, M, 3) float tensor of query points.
        vertices     (B, N, 3) float tensor of vertices (including padded).
        vertex_mask  (B, N)    bool tensor: False for real, True padded vertices.
        P0, P1       (B, E, 3) float tensors of segment endpoints.
        midpoints    (B, E, 3) float tensor of segment midpoints (including padded).
        segment_mask (B, E)    bool tensor: False for real, True padded segments.
        k            int       number of nearest segments to consider.

    Returns:
        d_min (B, M) tensor of min distances to real vertices or segments.
    """
    B, M, _ = pts.shape

    # 1) Batched vertex distances: (B, M, N)
    dists_v = torch.cdist(pts, vertices)  # supports batching
    inf = torch.finfo(dists_v.dtype).max
    # mask padded vertices
    dists_v = dists_v.masked_fill(vertex_mask.unsqueeze(1), inf)
    d_vert_min, _ = dists_v.min(dim=2)    # (B, M)

    # 2) Batched midpoint distances: (B, M, E)
    d_mid = torch.cdist(pts, midpoints)
    d_mid = d_mid.masked_fill(segment_mask.unsqueeze(1), inf)
    # top-k segment indices per batch
    if k < midpoints.size(1):
        # returns (B, M, k)
        _, idxs = d_mid.topk(k, largest=False, dim=2)
    else:
        idxs = torch.arange(midpoints.size(1), device=pts.device)\
                   .unsqueeze(0).unsqueeze(0)\
                   .expand(B, M, -1)

    # 3) Gather P0_k, P1_k: use gather on expanded tensors
    # Expand P0,P1 to (B, M, E, 3)
    P0_exp = P0.unsqueeze(1).expand(-1, M, -1, -1)
    P1_exp = P1.unsqueeze(1).expand(-1, M, -1, -1)
    # idxs: (B,M,k) -> need (B,M,k,3) for gather
    idxs_exp = idxs.unsqueeze(-1).expand(-1, -1, -1, 3)
    P0_k = torch.gather(P0_exp, 2, idxs_exp)  # (B, M, k, 3)
    P1_k = torch.gather(P1_exp, 2, idxs_exp)  # (B, M, k, 3)

    # 4) Exact distance to segments
    v = P1_k - P0_k                         # (B,M,k,3)
    vn2 = (v * v).sum(-1, keepdim=True)     # (B,M,k,1)
    vn2 = vn2.clamp_min(1e-12)

    qp0 = pts.unsqueeze(2) - P0_k           # (B,M,k,3)
    t = (qp0 * v).sum(-1, keepdim=True) / vn2  # (B,M,k,1)
    t_clamped = t.clamp(0.0, 1.0)
    proj = P0_k + t_clamped * v             # (B,M,k,3)

    d_seg = (pts.unsqueeze(2) - proj).norm(dim=-1)  # (B,M,k)
    d_seg_min, _ = d_seg.min(dim=2)          # (B,M)

    # 5) Combine
    return torch.min(d_vert_min, d_seg_min)


def point_to_graph_distance_torch_masked_batched_full(
    pts: torch.Tensor,
    vertices: torch.Tensor,
    vertex_mask: torch.BoolTensor,
    P0: torch.Tensor,
    P1: torch.Tensor,
    midpoints: torch.Tensor,
    segment_mask: torch.BoolTensor,
    k: int = 10
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batched GPU-accelerated distance from each query point to a masked graph
    (vertices + segments). Ignores padded vertices/segments.

    Shapes:
        pts          : (B, M, 3)
        vertices     : (B, N, 3)
        vertex_mask  : (B, N)    # True = padded, False = real
        P0, P1       : (B, E, 3) # segment endpoints
        midpoints    : (B, E, 3)
        segment_mask : (B, E)    # True = padded, False = real

    Returns:
        d_min         : (B, M)     minimal distances
        vectors       : (B, M, 3)  closest_point - pts
        closest_points: (B, M, 3)  closest points on the graph
    """
    device, dtype = pts.device, pts.dtype
    B, M, _ = pts.shape

    # Handle empty pts quickly
    if pts.numel() == 0:
        return (
            torch.empty(B, M, dtype=dtype, device=device),
            torch.empty(B, M, 3, dtype=dtype, device=device),
            torch.empty(B, M, 3, dtype=dtype, device=device),
        )

    inf = torch.finfo(dtype).max

    # ----------------------------
    # 1) Vertex branch (point-to-vertex)
    # ----------------------------
    if vertices.size(1) > 0:
        dists_v = torch.cdist(pts, vertices)  # (B, M, N)
        dists_v = dists_v.masked_fill(vertex_mask.unsqueeze(1), inf)
        d_vert_min, idx_vert_min = dists_v.min(dim=2)  # (B, M)
        # Gather closest vertices (B, M, 3)
        P_vert = torch.gather(
            vertices, 1, idx_vert_min.unsqueeze(-1).expand(-1, -1, 3)
        )
    else:
        d_vert_min = torch.full((B, M), inf, dtype=dtype, device=device)
        P_vert = torch.full((B, M, 3), torch.nan, dtype=dtype, device=device)

    # ----------------------------
    # 2) Segment branch (point-to-segment)
    # ----------------------------
    d_seg_min = torch.full((B, M), inf, dtype=dtype, device=device)
    P_seg = torch.full((B, M, 3), torch.nan, dtype=dtype, device=device)

    E = P0.size(1)
    if E > 0 and midpoints.size(1) == E:
        # Use midpoint distances to choose k candidates
        d_mid = torch.cdist(pts, midpoints)  # (B, M, E)
        d_mid = d_mid.masked_fill(segment_mask.unsqueeze(1), inf)
        current_k = min(k, E)
        if current_k > 0:
            _, idxs = d_mid.topk(current_k, largest=False, dim=2)  # (B, M, k)

            # Gather endpoints for top-k segments
            idxs_exp = idxs.unsqueeze(-1).expand(-1, -1, -1, 3)  # (B, M, k, 3)
            P0_k = torch.gather(P0.unsqueeze(1).expand(-1, M, -1, -1), 2, idxs_exp)
            P1_k = torch.gather(P1.unsqueeze(1).expand(-1, M, -1, -1), 2, idxs_exp)

            # Project each point onto each candidate segment
            v = P1_k - P0_k                               # (B, M, k, 3)
            vn2 = (v * v).sum(-1, keepdim=True).clamp_min(1e-12)  # (B, M, k, 1)
            qp0 = pts.unsqueeze(2) - P0_k                 # (B, M, k, 3)
            t = (qp0 * v).sum(-1, keepdim=True) / vn2     # (B, M, k, 1)
            t = t.clamp(0.0, 1.0)
            proj = P0_k + t * v                           # (B, M, k, 3)

            d_seg = (pts.unsqueeze(2) - proj).norm(dim=-1)  # (B, M, k)

            # Mask out padded segments among the k candidates
            seg_mask_k = torch.gather(
                segment_mask.unsqueeze(1).expand(-1, M, -1), 2, idxs
            )  # (B, M, k)
            d_seg_masked = d_seg.masked_fill(seg_mask_k, inf)

            # Best candidate per point
            d_best, idx_seg_min = d_seg_masked.min(dim=2)  # (B, M), (B, M)
            # Only write back where we actually had a finite candidate
            valid = d_best.isfinite()

            # Gather the corresponding projection points
            idx_seg_min_exp = idx_seg_min.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 3)
            P_seg_best = torch.gather(proj, 2, idx_seg_min_exp).squeeze(2)  # (B, M, 3)

            d_seg_min = torch.where(valid, d_best, d_seg_min)
            P_seg = torch.where(valid.unsqueeze(-1), P_seg_best, P_seg)

    # ----------------------------
    # 3) Combine vertex vs segment
    # ----------------------------
    use_vert = d_vert_min <= d_seg_min  # (B, M)
    d_min = torch.where(use_vert, d_vert_min, d_seg_min)
    closest_points = torch.where(use_vert.unsqueeze(-1), P_vert, P_seg)  # (B, M, 3)
    vectors = closest_points - pts
    del dists_v, d_mid
    return d_min, vectors, closest_points




def occupancy_sampling_cuda(padded_point_cloud: torch.Tensor,
                            samples: torch.Tensor,
                            vertex_mask: torch.BoolTensor,
                            midpoints: torch.Tensor,
                            P0: torch.Tensor,
                            P1: torch.Tensor,
                            segment_mask: torch.BoolTensor,
                            num_surface_samples: torch.Tensor,
                            cfg: OmegaConf,
                            k: int = 5) -> torch.Tensor:
    """
    GPU‐accelerated version of surface_weighted_sampling_v2:
      - samples surface points, near‐surface jitter, and uniform points
      - computes point‐to‐graph distance with masking
      - optionally exponentiates distances for crisp edges
    """
    dists, _, _ = point_to_graph_distance_torch_masked_batched_full(
        pts=samples,
        vertices=padded_point_cloud,
        vertex_mask=vertex_mask,
        P0=P0, P1=P1, midpoints=midpoints,
        segment_mask=segment_mask, k=k
    )
    radius = cfg.im_configs.training.occupancy_radius
    labels = dists <= radius  # The threhold we have decided
    assert torch.all(dists >= 0), "Negative distances detected. Check the input data."
    # Now check that our distance computation has no issues
    positions = torch.arange(labels.shape[1], device=labels.device).unsqueeze(0)  # (1, L)
    limit = num_surface_samples.unsqueeze(1)  # (B, 1)
    to_check = positions < limit
    selected = labels[to_check]  # (sum(num_surface_samples),)
    assert selected.all(), "Some labels[b, p] for p < num_surface_samples[b] are False"
    return labels.to(torch.float)


def distance_sampling_cuda(padded_point_cloud: torch.Tensor,
                            samples: torch.Tensor,
                            vertex_mask: torch.BoolTensor,
                            midpoints: torch.Tensor,
                            P0: torch.Tensor,
                            P1: torch.Tensor,
                            segment_mask: torch.BoolTensor,
                            num_surface_samples: torch.Tensor,
                            k: int = 10) -> torch.Tensor:
    """
    GPU‐accelerated version of surface_weighted_sampling_v2:
      - samples surface points, near‐surface jitter, and uniform points
      - computes point‐to‐graph distance with masking
      - optionally exponentiates distances for crisp edges
    """
    dists, _, _ = point_to_graph_distance_torch_masked_batched_full(
        pts=samples,
        vertices=padded_point_cloud,
        vertex_mask=vertex_mask,
        P0=P0, P1=P1, midpoints=midpoints,
        segment_mask=segment_mask, k=k
    )
    assert torch.all(dists >= 0), "Negative distances detected. Check the input data."
    # Now check that our distance computation has no issues
    positions = torch.arange(dists.shape[1], device=dists.device).unsqueeze(0)  # (1, L)
    limit = num_surface_samples.unsqueeze(1)  # (B, 1)
    to_check = positions < limit
    eps = 1e-7
    selected = dists[to_check] < eps  # (sum(num_surface_samples),)
    assert selected.all(), f"Some labels[b, p] for p < num_surface_samples[b] are beyond {eps}."
    return dists


def classify_queries_on_off_surface(
        queries: torch.Tensor,
        point_cloud: torch.Tensor,
        point_cloud_padding: torch.BoolTensor,
        tol: float = 1e-5
) -> torch.Tensor:
    """
    Classify each query point in a mini-batch as on-surface or off-surface,
    accounting for padded surface points.

    Args:
        queries (B, Q, 3): query points.
        point_cloud (B, N, 3): padded surface point clouds.
        point_cloud_padding (B, N): False for real surface points, True for padding.
        tol (float): distance threshold to consider "on-surface".

    Returns:
        on_surface (B, Q): True if the nearest real surface point is within tol.
        off_surface (B, Q): True if the nearest real surface point is > tol.
    """
    # Step 0: Changing the padding mask to make our lives easier.
    point_cloud_padding = ~point_cloud_padding  # True for real surface points, False for padding
    # Compute batched pairwise distances: (B, Q, N)
    dists = torch.cdist(queries, point_cloud)  # assumes both on same device and dtype

    # Invalidate padded points by setting their distances to +inf
    inf = torch.finfo(dists.dtype).max
    # Expand mask to (B, 1, N) -> (B, Q, N)
    valid_mask = point_cloud_padding.unsqueeze(1).expand_as(dists)
    dists[~valid_mask] = inf

    # Find minimum distance to any real surface point
    min_dists, _ = dists.min(dim=2)  # (B, Q)

    # Classify
    on_surface = min_dists <= tol
    return on_surface.to(torch.float32)


def define_grid_size(resolution: Tuple[float, float, float], num_points_per_axis: int, smallest_axis: int) -> Tuple[int, int, int]:
    # We already have grid-wise reslution. Hence,
    dx, dy, dz = resolution
    if smallest_axis == 0:
        N_x, s_x = num_points_per_axis, dx  # We use the x-axis for base resolution
        N_y = round(dx * num_points_per_axis / dy)
        N_z = round(dx * num_points_per_axis / dz)
    elif smallest_axis == 1:
        N_y, s_y = num_points_per_axis, dy  # We use the y-axis for base resolution
        N_x = round(dy * num_points_per_axis / dx)
        N_z = round(dy * num_points_per_axis / dz)
    elif smallest_axis == 2:
        N_z, s_z = num_points_per_axis, dz
        N_x = round(dz * num_points_per_axis / dx)
        N_y = round(dz * num_points_per_axis / dy)
    else:
        raise ValueError("Invalid smallest axis. Must be 0, 1, or 2.")
    return N_x, N_y, N_z


def create_chunked_prediction_grid(cfg, num_points_per_axis, chunk_size, device, model, data_dict, save_dir, resolution_tuple=None, smallest_axis=None):
    # num_points_per_axis, chunk_size = 350, 75
    # We decide the resolution of the grid points
    if resolution_tuple is not None:
        N_x, N_y, N_z = define_grid_size(resolution=resolution_tuple, num_points_per_axis=num_points_per_axis, smallest_axis=smallest_axis)
        grid_pts = grid_sampling(num_points_per_axis=(N_x, N_y, N_z))
    else:
        grid_pts = grid_sampling(num_points_per_axis=num_points_per_axis)  # (R, R, R)
        N_x = N_y = N_z = num_points_per_axis
    pred_flatten = torch.zeros((N_x * N_y* N_z), dtype=torch.float32, device=device)

    # We will chunk the grid points to avoid OOM issues
    batch_size_coords = chunk_size ** 3
    num_coords = N_x * N_y * N_z
    num_batch_coords = math.ceil(num_coords / batch_size_coords)
    grid_pts = grid_pts.contiguous().float().reshape(-1, 3) # Safer than using .view() since we are not sure about the memory layout
    # We should do FPS only once
    point_cloud_val = data_dict["point_cloud"].to(device)  # (B, N, 3)
    val_mask = data_dict["padding_mask"].to(device)
    val_filenames = data_dict["filename"]
    assert len(val_filenames) == 1, "Inference batch size must be 1."
    encoder_dict = model.encode(point_cloud_val, mask=val_mask, save_fps=False,
                                save_dir=save_dir, filename=val_filenames[0], extra_data=data_dict)
    for j in range(num_batch_coords):
        first_id = j * batch_size_coords
        last_id = min((j + 1) * batch_size_coords, num_coords)
        coordinates_curr = grid_pts[first_id:last_id]
        with torch.no_grad():
            coordinates_curr = coordinates_curr.unsqueeze(0).to(device)
            # The batched input is always padded. We always need to incldue the mask.
            # NOTE: Ideally the two alternatives should be equivalent.
            # However, sometimes I observe jaggered pattern at least initially.
            pred_inference = model.decode(encoder_dict['x'], coordinates_curr, encoder_dict['adaptive_latent_mask'])["field_out"].squeeze(-1)  # (B, M, 3)
            pred_flatten[first_id:last_id] = pred_inference.squeeze(0)

    return grid_pts, pred_flatten, val_filenames, N_x, N_y, N_z

def set_reproducible_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch RNGs
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # CuDNN deterministic settings (may slow things down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Enforce use of only deterministic algorithms (PyTorch ≥1.8)
    torch.use_deterministic_algorithms(True)

    # (Optional) For CUDA: ensure workspace-config for certain backends
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


def get_folder_name_from_ckpt_name(ckpt_name: str) -> str:
    if "best" in ckpt_name:
        return "epoch_best"
    # We use the regex expression to extract the folder name
    match = re.search(r"(epoch_\d+)", ckpt_name)
    if match:
        return match.group(1)  # -> "epoch_25000"
    raise ValueError(f"No epoch info in '{ckpt_name}'")


def get_checkpoint_dir(cfg) -> str:
    ckpt_loc = cfg.im_configs.training.ckpt_loc
    os.makedirs(ckpt_loc, exist_ok=True)
    target_type_dir = "occupancy"
    aug_str = "with_aug" if cfg.im_configs.training.use_data_augmentation else "no_aug"
    _, model_type = determine_model_type_and_name(cfg=cfg)
    if cfg.im_configs.training.is_baseline:
        return os.path.join(ckpt_loc, target_type_dir, model_type, get_complete_dataset_name(cfg), "baseline")
    # Similarly, the ablation of pseudo radius effects is treated differently.
    if cfg.im_configs.training.ablate_pseudo_rad_effects:
        return os.path.join(ckpt_loc, target_type_dir, model_type, get_complete_dataset_name(cfg),
                            "radius_ablation", f"_occ_radius_{cfg.im_configs.training.occupancy_radius}")
    save_dir = os.path.join(ckpt_loc, target_type_dir, model_type, get_complete_dataset_name(cfg), aug_str)
    return save_dir


def get_point_cloud_dir(cfg, is_eval=False) -> str:
    """
    Returns the directory where the point cloud data is saved.
    :param cfg: Configuration object
    :param is_eval: Allows to change the save directory during evaluation
    :return: Directory path as a string
    """
    pc_save_dir = cfg.im_configs.training.result_save_dir
    os.makedirs(pc_save_dir, exist_ok=True)
    target_type_dir = "occupancy"
    aug_str = "with_aug" if cfg.im_configs.training.use_data_augmentation else "no_aug"
    dataset_dir = get_complete_dataset_name(cfg)
    if is_eval and cfg.im_configs.dataset.test_dataset is not None:
        print("Switching to a different test dataset: ", cfg.im_configs.dataset.test_dataset)
        dataset_dir = f"{dataset_dir}_{cfg.im_configs.dataset.test_dataset}"
    _, model_type = determine_model_type_and_name(cfg=cfg)
    if cfg.im_configs.training.is_baseline:
        return os.path.join(pc_save_dir, target_type_dir, model_type, dataset_dir, "baseline")
    # Similarly, the ablation of pseudo radius effects is treated differently.
    if cfg.im_configs.training.ablate_pseudo_rad_effects:
        return os.path.join(pc_save_dir, target_type_dir, model_type, get_complete_dataset_name(cfg),
                            "radius_ablation", f"_occ_radius_{cfg.im_configs.training.occupancy_radius}")
    save_dir = os.path.join(pc_save_dir, target_type_dir, model_type, dataset_dir, aug_str)
    return save_dir


def get_complete_dataset_name(cfg):
    # Utility function written for handling scenarios where we want to use "expanded" dataset
    dataset_dir = cfg.im_configs.dataset.dataset_type
    if dataset_dir == "expand":
        # We replace the name with the combination of the "children" datasets
        dataset_dir = get_expanded_dataset_name(cfg=cfg)
    return dataset_dir

def determine_model_type_and_name(cfg) -> Tuple[str, str]:
    model_name = cfg.im_configs.training.model_name
    assert model_name in ["shape2vec", "vessel_tok"], "Invalid model name."
    model_type = cfg.im_configs.model.model_type
    return model_name, f"{model_type}_{model_name}"