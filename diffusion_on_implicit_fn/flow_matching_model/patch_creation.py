import os
from typing import Union, Tuple, Optional, List

import torch
from pytorch3d.ops import knn_points

from environment_setup import load_config
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp


@torch.no_grad()
def drop_knn_neighborhood_single(
    point_cloud: torch.Tensor,  # [N,3], cuda
    percent: float = 0.05,
    k: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Single-cloud: drop union of k-NN neighborhoods around random (percent) seeds.
    Returns (filtered_points, keep_mask).
    """
    assert point_cloud.ndim == 2 and point_cloud.shape[1] == 3, "point_cloud must be [N,3]"
    N = point_cloud.shape[0]
    if N == 0:
        return point_cloud, torch.zeros(0, dtype=torch.bool, device=point_cloud.device)

    pc = point_cloud.contiguous()
    M = max(1, int(round(percent * N)))
    M = min(M, N)

    seed_idx = torch.randperm(N, device=pc.device)[:M]
    points  = pc.unsqueeze(0)                             # [1,N,3]
    queries = pc.index_select(0, seed_idx).unsqueeze(0)   # [1,M,3]
    K = min(k, N)

    _, idx, _ = knn_points(queries, points, K=K, return_nn=True)  # idx: [1,M,K]
    drop_idx = torch.unique(idx.view(-1))                          # [D]
    keep_mask = torch.ones(N, dtype=torch.bool, device=pc.device)
    keep_mask[drop_idx] = False
    return pc[keep_mask], keep_mask


def _ensure_min_keep(keep_mask: torch.Tensor, min_keep: int) -> torch.Tensor:
    """
    If kept < min_keep, re-enable random dropped indices to reach min_keep.
    """
    device = keep_mask.device
    N = keep_mask.numel()
    keep_count = int(keep_mask.sum().item())

    if N <= min_keep:
        # For small samples, just keep all.
        return torch.ones(N, dtype=torch.bool, device=device)

    if keep_count >= min_keep:
        return keep_mask

    deficit = min_keep - keep_count
    dropped_idx = (~keep_mask).nonzero(as_tuple=False).view(-1)
    if dropped_idx.numel() == 0:
        return keep_mask
    pick = dropped_idx[torch.randperm(dropped_idx.numel(), device=device)[:deficit]]
    keep_mask[pick] = True
    return keep_mask


@torch.no_grad()
def batch_random_sample_points(
    point_cloud: torch.Tensor,                   # [B, Nmax, C], cuda
    valid_mask: Optional[torch.Tensor] = None,   # [B, Nmax] bool, True=valid
    num_samples: int = 2000,
    return_masks: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Randomly sample num_samples points from each point cloud in the batch, considering only valid points.
    If there are fewer than num_samples valid points, sample with replacement to ensure output size.
    Args:
        point_cloud: [B, Nmax, C] (CUDA recommended)
        valid_mask:  [B, Nmax] bool, True=valid; if None, all points are valid.
        num_samples: number of points to sample per batch item
        return_masks: if True, also return [B, Nmax] keep-mask aligned to input
    Returns:
        sampled_padded: [B, num_samples, C] — sampled points per batch item
        padded_out:    [B, num_samples] bool Check what elements are padded if any (or None if return_masks=False)
        sampled_lengths:  [B] int tensor, number of unique sampled points per batch item
    """
    assert point_cloud.ndim == 3, f"point_cloud must be [B,Nmax,C], found {point_cloud.shape}"
    B, Nmax, C = point_cloud.shape
    device = point_cloud.device

    if valid_mask is None:
        valid_mask = torch.ones((B, Nmax), dtype=torch.bool, device=device)
    else:
        assert valid_mask.shape == (B, Nmax), "valid_mask must be [B, Nmax]"
        if valid_mask.dtype != torch.bool:
            valid_mask = valid_mask.to(torch.bool)

    sampled_padded = torch.zeros((B, num_samples, C), dtype=point_cloud.dtype, device=device)
    # Padding => True
    padded_out = torch.ones((B, num_samples), dtype=torch.bool, device=device) if return_masks else None
    sampled_lengths = torch.zeros(B, dtype=torch.long, device=device)

    for b in range(B):
        valid_b = valid_mask[b]                           # [Nmax]
        idx_b = valid_b.nonzero(as_tuple=False).view(-1)  # [Nb]
        Nb = idx_b.numel()
        if Nb == 0:
            raise ValueError(f"Batch item {b} has no valid points to process.")

        pc_b = point_cloud[b, idx_b, :]                   # [Nb,C]

        if Nb >= num_samples:
            sample_idx = torch.randperm(Nb, device=device)[:num_samples]
            sampled_b = pc_b[sample_idx]
        else:
            # Sample with replacement if not enough points
            sample_idx = torch.randint(0, Nb, (num_samples,), device=device)
            sampled_b = pc_b[sample_idx]

        sampled_padded[b, :, :] = sampled_b
        sampled_lengths[b] = Nb if Nb < num_samples else num_samples

        if return_masks:
            padded_out[b, :Nb] = False

    return sampled_padded, padded_out, sampled_lengths

@torch.no_grad()
def batch_drop_knn_neighborhood(
    point_cloud: torch.Tensor,                   # [B, Nmax, 3], cuda
    valid_mask: Optional[torch.Tensor] = None,   # [B, Nmax] bool, True=valid
    percent: float = 0.05,
    k: int = 20,
    min_keep: int = 1000,
    return_masks: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Batched version with padding support and a min-keep guarantee.

    Inputs:
      point_cloud: [B, Nmax, 3] (CUDA recommended)
      valid_mask:  [B, Nmax] bool, True=valid; if None, all points are valid.
      percent:     fraction of valid points to seed
      k:           k-NN neighborhood size
      min_keep:    enforce keeping at least this many points per item
      return_masks: if True, also return [B, Nmax] keep-mask aligned to input

    Returns:
      kept_padded:   [B, Nmax, 3] — per item, the first kept_lengths[b] rows are valid kept points; remainder undefined/zero
      keep_masks:    [B, Nmax] bool keep mask aligned to the input (or None if return_masks=False)
      kept_lengths:  [B] int tensor, number of kept points per batch item
    """
    # Since we can have tangent + curvature information as well
    assert point_cloud.ndim == 3 and point_cloud.shape[-1] in [3, 7] , f"point_cloud must be [B,Nmax,3] or [B,Nmax,7], found {point_cloud.shape}"
    B, Nmax, C = point_cloud.shape
    device = point_cloud.device

    if valid_mask is None:
        valid_mask = torch.ones((B, Nmax), dtype=torch.bool, device=device)
    else:
        assert valid_mask.shape == (B, Nmax), "valid_mask must be [B, Nmax]"
        if valid_mask.dtype != torch.bool:
            valid_mask = valid_mask.to(torch.bool)

    kept_padded = torch.zeros((B, Nmax, C), dtype=point_cloud.dtype, device=device)
    padding_mask = torch.ones((B, Nmax), dtype=torch.bool, device=device)  # Everything is initially padding
    keep_masks_out = torch.zeros((B, Nmax), dtype=torch.bool, device=device) if return_masks else None

    for b in range(B):
        valid_b = valid_mask[b]                           # [Nmax]
        idx_b = valid_b.nonzero(as_tuple=False).view(-1)  # [Nb]
        Nb = idx_b.numel()
        if Nb == 0:
            raise ValueError(f"Batch item {b} has no valid points to process.")

        pc_b = point_cloud[b, idx_b, :]                   # [Nb,C]

        if Nb <= min_keep:
            # Keep all valid points.
            keep_mask_b = torch.ones(Nb, dtype=torch.bool, device=device)
            kept_b = pc_b
        else:
            # Drop KNN neighborhoods, then enforce min_keep.
            # We hard code 3 since we know the first 3 channels are XYZ
            _, keep_mask_b = drop_knn_neighborhood_single(pc_b[:, :3], percent=percent, k=k)
            keep_mask_b = _ensure_min_keep(keep_mask_b, min_keep=min_keep)
            kept_b = pc_b[keep_mask_b]

        n_kept = kept_b.shape[0]
        kept_padded[b, :n_kept, :] = kept_b
        padding_mask[b, :n_kept] = False

        if return_masks:
            tmp = torch.zeros(Nmax, dtype=torch.bool, device=device)
            tmp[idx_b] = keep_mask_b
            keep_masks_out[b] = tmp

    return kept_padded, padding_mask, keep_masks_out

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    import pyvista as pv
    cfg = load_config()
    vtp_file = os.path.join(cfg.setup.ALL_CENTERLINES_PATH, "ATM2022_ATM_021_0000_graph.vtp")
    graph_data = load_scaled_vtp(filename=vtp_file)
    # Also save this scaled version for reference
    cloud_base = pv.PolyData(graph_data.points)
    cloud_base.save("scaled_ATM2022_ATM_021_0000_graph.vtp")
    pts = torch.from_numpy(graph_data.points).float().cuda()
    padded_kpts, mask, _ = batch_drop_knn_neighborhood(pts.unsqueeze(0), percent=0.05, k=20, return_masks=True)
    print(f"Input: {pts.shape}, kept: {(~mask).sum(dim=1)}, dropped: {mask.sum().item()}")
    # Save this kept_pts as vtp for visualization
    # Let us take the valid section out
    padded_kpts = padded_kpts.squeeze(0)  # [Nmax, C]
    kept_pts = padded_kpts[: (~mask).sum(), :]  # [M,C]
    kept_pts = kept_pts.squeeze(0)
    cloud = pv.PolyData(kept_pts.cpu().numpy())
    cloud.save("debug_dropped_knn_neighborhood_ATM2022_ATM_021_0000_graph.vtp")