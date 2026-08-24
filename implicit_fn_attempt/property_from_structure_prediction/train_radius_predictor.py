import os

import numpy as np
import pyvista as pv
import torch
import torch.nn as nn
import wandb
from torch.nn.utils.rnn import pad_sequence
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import torch.nn.functional as F
import matplotlib.pyplot as plt

from environment_setup import PROJECT_ROOT_DIR, PAD_TOKEN, load_config, category_id_to_name, \
    get_dataset_name_from_category
from implicit_fn_attempt.im_dataset.sampling_utils import rotate_point_cloud
from implicit_fn_attempt.im_models.vessel_tok import PointEmbed
from implicit_fn_attempt.im_training.train_utils import set_reproducible_seed
from utils.file_utils import load_pickle


########################################
# Important utility functions.
def load_scaled_vtp_with_edge_information(graph_filename) -> (np.ndarray, torch.Tensor, torch.Tensor):
    """
    Loads the cow dataset as a file and returns the pytorch geometric graph object
    :param graph_filename: Absolute path of the file to load
    :return: pyG graph file
    """
    graph_data = pv.read(graph_filename)
    xmin, xmax, ymin, ymax, zmin, zmax = graph_data.bounds
    # 2) Compute center of the bounding box
    center = np.array([
        (xmax + xmin) / 2.0,
        (ymax + ymin) / 2.0,
        (zmax + zmin) / 2.0
    ], dtype=float)

    # 3) Translate so center → origin
    graph_data.points -= center

    # 4) Compute half‐extents, then pick the largest one for isotropic scale
    half_extents = np.array([
        (xmax - xmin) / 2.0,
        (ymax - ymin) / 2.0,
        (zmax - zmin) / 2.0
    ], dtype=float)
    scale = half_extents.max()
    graph_data.points /= scale  # now all coords ∈ [−1,1], aspect ratio preserved
    # Let us use a fixed radius value for occupancy. This gives a notion of thickness to the centerlines
    scaled_radius = graph_data.cell_data['avg_radius'] / scale

    edge_index = torch.tensor(np.asarray(graph_data.lines.reshape(-1, 3)), dtype=torch.int64)[:, 1:]  # [E, 2]
    edge_attr = torch.tensor(np.asarray(scaled_radius), dtype=torch.float32)  # [E]

    return graph_data.points, edge_index, edge_attr


# A utility function to convert save vtp files.
def save_as_vtp(nodes, edge_index, edge_attr, save_path: str):
    """
    Utility function to save the pytorch_geometric graph as a vtp
    :param nodes: 3d coordinates as torch.tensor
    :param edge_index: (2, E) edge indices
    :param edge_attr: E, edge attributes
    :param idx: An identifier for the saved file
    :param save_path: Absolute path to save the file at
    :return:
    """
    mesh_edge = np.concatenate((np.int32(2 * np.ones((1, edge_index.shape[1]))), edge_index), 0)
    mesh = pv.UnstructuredGrid(mesh_edge.T, np.array([4] * len(edge_attr)), nodes.numpy())
    # mesh.cell_data['labels'] = edge_attr.numpy()
    mesh.cell_data['avg_radius'] = edge_attr
    mesh_structured = mesh.extract_surface(algorithm='dataset_surface')
    mesh_structured.save(save_path)


########################################
# The Radius Dataset class
class RadiusDataset(torch.utils.data.Dataset):
    """
    Dataset for training the radius predictor
    """
    def __init__(self, cfg, split, dataset_category):
        self.cfg = cfg
        self.split = split
        self.base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
        # self.data = load_pickle(os.path.join(self.base_location, f"{split}_combined_files.pkl"))  # train/val/test_*.pkl
        self.data = load_pickle(os.path.join(self.base_location, f"{split}_combined_files.pkl"))  # train/val/test_*.pkl
        # Let us limit to atm and costa samples only.
        print(f"Original length {len(self.data)}")
        # We get the values corresponding to the category.
        dataset_names = get_dataset_name_from_category(cat_name=dataset_category)
        # We have a hack here
        if dataset_names[0] == "pulmonayAV":
            print("Hacky hack hack!!!")
            dataset_names[0] = "pulmonary"
        # Now, we filter the dataset.
        # self.data = [x for x in self.data if "atm" in os.path.basename(x).lower()]
        self.data = [x for x in self.data if any(name in os.path.basename(x).lower() for name in dataset_names)]
        self.category_iden = dataset_category
        print(f"After filtering length {len(self.data)}")
        self.filename_to_mesh_dict = self.build_filename_to_mesh_dict()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename = self.data[idx]  # The graph filename
        filename = os.path.basename(filename)

        points, edge_index, edge_attr = self.filename_to_mesh_dict[filename]
        # --- FILTER: keep only edges with radius > 0 ---
        keep = edge_attr > 0
        edge_index = edge_index[keep]  # [E', 2]
        edge_attr = edge_attr[keep]  # [E']
        # Augmentations on the train split.
        if self.split == "train":
            points, rotation_matrix, com = rotate_point_cloud(points)
            isotropic_translation = np.random.normal(loc=0, scale=0.001, size=(3,))
            points += isotropic_translation
            # Random node jitter
            points += np.random.normal(loc=0, scale=0.005, size=points.shape)
        point_cloud = torch.as_tensor(points, dtype=torch.float32)  # [N, 3]

        return {
            "point_cloud": point_cloud,
            "edge_index": edge_index,  # [E,2]
            "edge_attr": edge_attr,  # [E]
            "filename": filename,
        }

    def build_filename_to_mesh_dict(self):
        """
        Load all mesh files in memory so that IO can be reduced
        """
        filename_to_mesh_dict = {}
        for filename in self.data:
            filename = os.path.basename(filename)
            filename_to_mesh_dict[filename] = load_scaled_vtp_with_edge_information(
                os.path.join(self.cfg.setup.ALL_CENTERLINES_PATH, filename)
            )
        return filename_to_mesh_dict


# We need to build the collate function with appropriate padding for the point clouds and targets.
# This is because different samples might have different number of points.
def radius_collate_fn(batch):
    """
    Pads nodes and edges separately.

    Returns:
      point_cloud:       [B, maxN, 3]
      node_padding_mask: [B, maxN] True where PAD
      edge_index:        [B, maxE, 2] padded with -1
      edge_attr:         [B, maxE] padded with PAD_TOKEN
      edge_padding_mask: [B, maxE] True where PAD
      filename:          list[str]
    """
    B = len(batch)

    pts_list = [b["point_cloud"] for b in batch]  # [Ni,3]
    ei_list = [b["edge_index"] for b in batch]  # [Ei,2]
    ea_list = [b["edge_attr"] for b in batch]  # [Ei]

    node_lengths = torch.as_tensor([t.size(0) for t in pts_list], dtype=torch.long)
    maxN = int(node_lengths.max().item()) if B > 0 else 0

    edge_lengths = torch.as_tensor([t.size(0) for t in ea_list], dtype=torch.long)
    maxE = int(edge_lengths.max().item()) if B > 0 else 0

    padded_point_cloud = pad_sequence(pts_list, batch_first=True, padding_value=float(PAD_TOKEN))  # [B,maxN,3]

    # node padding mask
    arN = torch.arange(maxN)
    node_padding_mask = arN.unsqueeze(0).expand(B, -1) >= node_lengths.unsqueeze(1)  # [B,maxN]

    # pad edges
    padded_edge_index = pad_sequence(ei_list, batch_first=True, padding_value=-1)  # [B,maxE,2]
    padded_edge_attr = pad_sequence(ea_list, batch_first=True, padding_value=float(PAD_TOKEN))  # [B,maxE]

    arE = torch.arange(maxE)
    edge_padding_mask = arE.unsqueeze(0).expand(B, -1) >= edge_lengths.unsqueeze(1)  # [B,maxE]

    return {
        "point_cloud": padded_point_cloud,
        "node_padding_mask": node_padding_mask,
        "edge_index": padded_edge_index,
        "edge_attr": padded_edge_attr,
        "edge_padding_mask": edge_padding_mask,
        "filename": [b["filename"] for b in batch],
    }


########################################
# Computing the bin thresholds for balanced training.

def compute_train_radius_thresholds(train_dataset, tau_quantile: float = 0.01):
    import matplotlib.pyplot as plt
    # Collect all radii from the train split
    radii_list = []
    for filename, (points, edge_index, edge_attr) in train_dataset.filename_to_mesh_dict.items():
        # edge_attr is torch.Tensor [E] from load_scaled_vtp_with_edge_information
        if torch.is_tensor(edge_attr):
            arr = edge_attr.detach().cpu().numpy()
        else:
            arr = np.asarray(edge_attr)
        radii_list.append(arr.astype(np.float64).reshape(-1))

    y = np.concatenate(radii_list, axis=0)
    y = y[np.isfinite(y)]
    if y.size == 0:
        raise RuntimeError("No valid radii found in TRAIN split.")

    # Radii should be non-negative, but keep abs() for safety
    abs_y = np.abs(y)

    q50, q90, q99 = np.quantile(y, [0.5, 0.90, 0.99]).tolist()
    tau = float(np.quantile(abs_y, tau_quantile))

    # Avoid tau becoming 0 in degenerate cases
    eps = 1e-8
    tau = max(tau, eps)

    print("[Train stats] Computed on TRAIN split only:")
    print(f"[Train stats] tau (q{int(tau_quantile*100):02d}(|y|))={tau:.6e}")
    print(f"[Train stats] q01(y)={float(q50):.6e} | q90(y)={float(q90):.6e}| q99(y)={float(q99):.6e}")
    print(f"[Train stats] num_edges={y.size}")

    # -----------------------------
    # Plot: raw distribution (linear)
    # -----------------------------
    plt.figure()
    plt.hist(y, bins=200)
    plt.title("Train radius distribution (linear)")
    plt.xlabel("radius")
    plt.ylabel("count")
    plt.axvline(q50, linestyle="--", label=f"q01={q50:.2e}")
    plt.axvline(q90, linestyle="--", label=f"q01={q90:.2e}")
    plt.axvline(q99, linestyle="--", label=f"q99={q99:.2e}")
    plt.axvline(tau, linestyle="--", label=f"tau={tau:.2e}")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # -----------------------------
    # Plot: distribution in log space (more informative with heavy tails)
    # Only plot positive values
    # -----------------------------
    y_pos = y[y > 0]
    if y_pos.size > 0:
        plt.figure()
        plt.hist(np.log10(y_pos), bins=200)
        plt.title("Train radius distribution (log10)")
        plt.xlabel("log10(radius)")
        plt.ylabel("count")
        plt.axvline(np.log10(max(q50, eps)), linestyle="--", label=f"log10(q01)={np.log10(max(q50, eps)):.2f}")
        plt.axvline(np.log10(max(q90, eps)), linestyle="--", label=f"log10(q01)={np.log10(max(q90, eps)):.2f}")
        plt.axvline(np.log10(max(q99, eps)), linestyle="--", label=f"log10(q99)={np.log10(max(q99, eps)):.2f}")
        plt.axvline(np.log10(max(tau, eps)), linestyle="--", label=f"log10(tau)={np.log10(max(tau, eps)):.2f}")
        plt.legend()
        plt.tight_layout()
        plt.show()
    else:
        print("[Train stats] Skipping log10 plot because no positive radii were found.")

    return float(q50), float(q90), float(q99), float(tau)


########################################


class TransformerEdgeRegressor(nn.Module):
    """
    Encode nodes with transformer; predict edge property for each (u,v) in edge_index.
    """

    def __init__(
            self,
            dim: int = 512,
            number_of_heads: int = 8,
            dim_head: int = 64,
            depth: int = 6,
            mlp_ratio: float = 4.0,
            dropout: float = 0.0,
    ):
        super().__init__()

        if dim % number_of_heads != 0:
            raise ValueError(f"`dim` must be divisible by `number_of_heads`. Got dim={dim}, heads={number_of_heads}.")

        implied_dim = number_of_heads * dim_head
        if implied_dim != dim:
            raise ValueError(
                f"Given number_of_heads={number_of_heads} and dim_head={dim_head}, "
                f"implied dim is {implied_dim}, but got dim={dim}. "
                f"Either set dim = heads * dim_head, or change dim_head to dim // heads."
            )

        self.point_embed = PointEmbed(dim=dim)

        ff_dim = int(dim * mlp_ratio)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=number_of_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)

        # Edge head: uses (h_u, h_v) -> scalar
        self.edge_head = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
            nn.Softplus()
        )

    def forward(self, point_cloud, node_padding_mask, edge_index):
        """
        point_cloud:       [B, N, 3]
        node_padding_mask: [B, N] True where PAD
        edge_index:        [B, E, 2] padded with -1
        edge_padding_mask: [B, E] True where PAD

        returns:
          pred_edge: [B, E]
        """
        # Node encoding
        x = self.point_embed(point_cloud)  # [B,N,dim]
        h = self.encoder(x, src_key_padding_mask=node_padding_mask)  # [B,N,dim]

        # Gather endpoints for each edge
        # Clamp -1 pads to 0 so gather doesn't crash; they'll be masked out by edge_padding_mask in loss.
        edge_index_safe = edge_index.clamp(min=0)

        u = edge_index_safe[..., 0]  # [B,E]
        v = edge_index_safe[..., 1]  # [B,E]

        # gather along node dimension
        hu = torch.gather(h, dim=1, index=u.unsqueeze(-1).expand(-1, -1, h.size(-1)))  # [B,E,dim]
        hv = torch.gather(h, dim=1, index=v.unsqueeze(-1).expand(-1, -1, h.size(-1)))  # [B,E,dim]

        edge_feat = torch.cat([hu, hv], dim=-1)  # [B,E,2*dim]
        pred_edge = self.edge_head(edge_feat).squeeze(-1)  # [B,E]

        return pred_edge


########################################

# Checkpointing
def save_im_model_and_optimizer(save_dir, model, optimizer, name, epoch, best_val_loss, scheduler):
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, name)

    torch.save(
        {
            "epoch": int(epoch),
            "best_val_loss": float(best_val_loss),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        ckpt_path,
    )


def load_regression_model_and_optimizer(model, name, optimizer=None, scheduler=None, map_location="cpu"):
    ckpt = torch.load(name, map_location=map_location)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    start_epoch = int(ckpt.get("epoch", 0))
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    return start_epoch, best_val_loss


########################################
# Forward pass
def forward_pass(model, data_dict, device, cfg):
    point_cloud = data_dict["point_cloud"].to(device, non_blocking=True)
    node_padding_mask = data_dict["node_padding_mask"].to(device, non_blocking=True).bool()

    edge_index = data_dict["edge_index"].to(device, non_blocking=True)
    edge_padding_mask = data_dict["edge_padding_mask"].to(device, non_blocking=True).bool()

    target = data_dict["edge_attr"].to(device, non_blocking=True).float()  # [B,E]

    pred = model(point_cloud, node_padding_mask, edge_index).float()  # [B,E]

    return pred, target, edge_padding_mask


########################################
# Training
def train_model(model,
                num_epochs,
                device,
                train_dataloader,
                val_dataloader,
                cfg,
                resume_ckpt,
                dataset_category):
    """
    Train the property predictor using a *relative* regression loss.

    [CHANGED] RelativeMSE with tau floor for stability near 0:
        loss = mean( ((pred - y) / (|y| + tau))^2 )

    Ideal best = 0.0 (no fixed upper bound).
    """
    lr = cfg.radius_pred_configs.training.lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=cfg.radius_pred_configs.training.min_lr,
    )

    save_dir = cfg.radius_pred_configs.training.ckpt_loc
    os.makedirs(save_dir, exist_ok=True)

    model.to(device)
    model.train()

    loss_name = "RelMSE"

    q50, q90, q99, tau = compute_train_radius_thresholds(train_dataset=train_dataloader.dataset)
    # Tune this based on your scale. Since your radii are often ~1e-2, tau=1e-3 is a reasonable start.
    # tau = 1e-3

    start_epoch = 0
    best_val_loss = float("inf")

    if resume_ckpt is not None:
        map_loc = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        start_epoch, best_val_loss = load_regression_model_and_optimizer(
            model=model,
            name=resume_ckpt,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=map_loc,
        )
        model.train()
        print(f"[Resume] Loaded checkpoint '{resume_ckpt}' at epoch {start_epoch} with best_val_loss={best_val_loss:.6f}")
    else:
        print("[Resume] No checkpoint found to resume from. Starting from scratch.")

    pbar = tqdm(range(start_epoch + 1, num_epochs + 1), dynamic_ncols=False)

    for epoch in pbar:
        train_loss = 0.0

        for train_data_dict in train_dataloader:
            pred_train, target_train, edge_padding_mask = forward_pass(
                model=model,
                data_dict=train_data_dict,
                device=device,
                cfg=cfg,
            )

            # Mask out PAD positions from loss
            valid_mask = ~edge_padding_mask  # [B,maxE]
            pred_valid = pred_train[valid_mask]
            target_valid = target_train[valid_mask]

            loss = compute_mse_loss(pred_valid, target_valid, tau, q50, q90, q99, dataset_category=dataset_category)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_dataloader)

        # Validation
        model.eval()
        with torch.no_grad():
            valid_loss = 0.0
            for val_data_dict in val_dataloader:
                pred_val, target_val, padding_mask = forward_pass(
                    model=model,
                    data_dict=val_data_dict,
                    device=device,
                    cfg=cfg,
                )

                valid_mask = ~padding_mask
                pred_valid = pred_val[valid_mask]
                target_valid = target_val[valid_mask]

                loss_val = compute_mse_loss(pred_valid, target_valid, tau, q50, q90, q99, dataset_category=dataset_category)

                valid_loss += loss_val.item()

            avg_valid_loss = valid_loss / len(val_dataloader)

        # Save periodically + save best
        if epoch % cfg.radius_pred_configs.training.save_every == 0:
            save_im_model_and_optimizer(
                save_dir=save_dir,
                model=model,
                optimizer=optimizer,
                name=f"model_{dataset_category}_epoch_{epoch}.pth",
                epoch=epoch,
                best_val_loss=best_val_loss,
                scheduler=scheduler,
            )

        if avg_valid_loss < best_val_loss:
            best_val_loss = avg_valid_loss
            print(f"Saving new best model with val_loss={best_val_loss:.6f} at epoch {epoch}")
            save_im_model_and_optimizer(
                save_dir=save_dir,
                model=model,
                optimizer=optimizer,
                name=f"best_model_{dataset_category}.pth",
                epoch=epoch,
                best_val_loss=best_val_loss,
                scheduler=scheduler,
            )

        # Logging
        last_val_loss = avg_valid_loss
        logger_dict = {
            f"Train_{loss_name}": avg_train_loss,
            f"Val_{loss_name}": last_val_loss,
            "lr": scheduler.get_last_lr()[0],
        }
        pbar.set_postfix(**logger_dict)

        wandb.log(
            {
                f"{loss_name}/Train": avg_train_loss,
                f"{loss_name}/Val": avg_valid_loss,
                "lr": scheduler.get_last_lr()[0],
                "epoch": epoch,
            }
        )

        model.train()
        scheduler.step()

    # Save last
    save_im_model_and_optimizer(
        save_dir=save_dir,
        model=model,
        optimizer=optimizer,
        name="last.pth",
        epoch=num_epochs,
        best_val_loss=best_val_loss,
        scheduler=scheduler,
    )

    return os.path.join(save_dir, f"best_model_{dataset_category}.pth")


def compute_mse_loss(pred_valid, target_valid, tau, q50, q90, q99, dataset_category):
    if dataset_category == "costa":
        # For COSTA, the radius range is not so diverse.
        # We can do a bucketing but, not doing the bucketing seems to be better.
        # So, we stick with the simple relative error loss without bucketing for COSTA.
        rel_err = torch.log(pred_valid + 1e-5) - torch.log(target_valid + 1e-5)
        return  F.smooth_l1_loss(rel_err, torch.zeros_like(rel_err), beta=1.0, reduction="mean")
    # Bucketing done for the other categories with more diverse radius values.
    # We bucket into 4 buckets based on the quantiles, and average the loss across the buckets to give more balanced training across the range.
    thr = torch.tensor([q50, q90, q99], device=target_valid.device)
    bin_id = torch.bucketize(target_valid, thr)
    loss = 0.0
    num = 0
    rel_err = torch.log(pred_valid + 1e-5) - torch.log(target_valid + 1e-5)
    per_edge = F.smooth_l1_loss(rel_err, torch.zeros_like(rel_err), beta=1.0, reduction="mean")
    for b in range(4):
       m = (bin_id == b)
       if m.any():
           loss = loss + per_edge[m].mean()
           num += 1
    loss = loss / max(num, 1)
    # We add some normal MSE loss for the thick radius terms.
    tail_mask = target_valid > thr[1] # q90 percentile
    if tail_mask.any():
       abs_err = pred_valid - target_valid
       per_edge_abs = F.smooth_l1_loss(
           abs_err, torch.zeros_like(abs_err), reduction="none"
       )
       loss_tail = per_edge_abs[tail_mask].mean()
    else:
       loss_tail = torch.tensor(0.0, device=target_valid.device)
    loss = loss + 0.25 * loss_tail
    return loss


########################################
def _category_colors(category_name: str):
    """
    Returns (main_color, ideal_color) for the category.
    Colors are matplotlib-friendly names.
    """
    cmap = {
        "Airway": ("saddlebrown", "peru"),     # brown + lighter brown
        "Pulmonary": ("forestgreen", "limegreen"),   # green + lighter green
        "Costa": ("royalblue", "deepskyblue"), # blue + lighter blue
        "Pulmonary-AV": ("purple", "plum"),     # chosen: purple + lighter purple
    }
    if category_name not in cmap:
        raise ValueError(f"Unknown category_name='{category_name}'. Expected one of {list(cmap.keys())}.")
    return cmap[category_name]


@torch.inference_mode()
def plot_calibration_curve_only(
    model: torch.nn.Module,
    cfg,
    best_ckpt_path: str,
    device: torch.device,
    test_dataset: torch.utils.data.Dataset,
    plot_dir: str,
    dataset_category: str,
    bins_calibration: int = 40,
    eps: float = 1e-8,
    use_log_x: bool = False,
    # -------------------
    # [ADDED] minimal: allow plotting into provided axes
    # -------------------
    ax=None,
):
    """
    Calibration curve only, with category-specific colors.

    Legend: top-left
    Metrics box: bottom-right

    "Ideal" line means y_pred == y_gt (perfect calibration).
    """
    os.makedirs(plot_dir, exist_ok=True)
    main_color, ideal_color = _category_colors(dataset_category)

    # Load checkpoint
    map_loc = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_regression_model_and_optimizer(
        model=model,
        name=best_ckpt_path,
        optimizer=None,
        scheduler=None,
        map_location=map_loc,
    )
    model.to(device)
    model.eval()

    preds_all = []
    gts_all = []

    pbar = tqdm(range(len(test_dataset)), desc=f"Collect preds ({dataset_category})", dynamic_ncols=False)
    for idx in pbar:
        sample = test_dataset[idx]
        N = sample["point_cloud"].shape[0]
        E = sample["edge_attr"].shape[0]

        batch = {
            "point_cloud": sample["point_cloud"].unsqueeze(0),
            "node_padding_mask": torch.zeros(1, N, dtype=torch.bool),
            "edge_index": sample["edge_index"].unsqueeze(0),
            "edge_padding_mask": torch.zeros(1, E, dtype=torch.bool),
            "edge_attr": sample["edge_attr"].unsqueeze(0),
        }

        pred, target, edge_padding_mask = forward_pass(model=model, data_dict=batch, device=device, cfg=cfg)
        valid_mask = ~edge_padding_mask

        pred_valid = pred[valid_mask].detach().cpu().numpy().astype(np.float64).reshape(-1)
        gt_valid = target[valid_mask].detach().cpu().numpy().astype(np.float64).reshape(-1)

        preds_all.append(pred_valid)
        gts_all.append(gt_valid)

    yhat = np.concatenate(preds_all, axis=0)
    y = np.concatenate(gts_all, axis=0)

    m = np.isfinite(y) & np.isfinite(yhat)
    y = y[m]
    yhat = yhat[m]
    if y.size == 0:
        raise RuntimeError("No valid edges found for calibration plot.")

    # Metrics
    err = yhat - y
    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))

    sse = float(np.sum(err * err))
    y_mean = float(np.mean(y))
    sst = float(np.sum((y - y_mean) ** 2))
    r2 = float("nan") if sst <= 0 else (1.0 - sse / sst)

    smape = float(np.mean(2.0 * np.abs(err) / (np.abs(y) + np.abs(yhat) + eps)))

    metrics = {"r2": r2, "rmse": rmse, "mae": mae, "smape": smape, "n_edges": int(y.size)}

    print(f"[{dataset_category}] R^2={r2:.6f} | RMSE={rmse:.6e} | MAE={mae:.6e} | sMAPE={smape:.6f} | edges={y.size}")

    # Calibration bins (GT quantiles)
    qs = np.linspace(0.0, 1.0, bins_calibration + 1)
    edges = np.quantile(y, qs)
    edges = np.unique(edges)
    if edges.size < 5:
        raise RuntimeError("Not enough unique GT values to form calibration bins.")

    bin_ids = np.digitize(y, edges[1:-1], right=True)

    bin_gt_mean, bin_pred_mean, bin_pred_q25, bin_pred_q75 = [], [], [], []
    for b in range(edges.size - 1):
        mb = bin_ids == b
        if not np.any(mb):
            continue
        gt_b = y[mb]
        pred_b = yhat[mb]
        bin_gt_mean.append(float(np.mean(gt_b)))
        bin_pred_mean.append(float(np.mean(pred_b)))
        bin_pred_q25.append(float(np.quantile(pred_b, 0.25)))
        bin_pred_q75.append(float(np.quantile(pred_b, 0.75)))

    bin_gt_mean = np.asarray(bin_gt_mean)
    bin_pred_mean = np.asarray(bin_pred_mean)
    bin_pred_q25 = np.asarray(bin_pred_q25)
    bin_pred_q75 = np.asarray(bin_pred_q75)

    lo = float(min(bin_gt_mean.min(), bin_pred_mean.min()))
    hi = float(max(bin_gt_mean.max(), bin_pred_mean.max()))

    # -------------------
    # Plot (standalone if ax is None, otherwise plot into provided ax)
    # -------------------
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots()
        created_fig = True

    ax.fill_between(
        bin_gt_mean, bin_pred_q25, bin_pred_q75,
        alpha=0.18, label=f"{dataset_category} IQR", color=main_color
    )
    ax.plot(
        bin_gt_mean, bin_pred_mean,
        # marker="o",
        linewidth=1.5, label=f"{dataset_category} mean", color=main_color
    )

    # Ideal line: perfect calibration (y_pred = y_gt)
    ax.plot([lo, hi], [lo, hi], linewidth=1.5, label="Ideal (ŷ=y)", color=ideal_color)

    ax.set_xlabel("Mean GT radius (per quantile bin)")
    ax.set_ylabel("Pred radius")
    ax.set_title(f"{dataset_category}")

    ax.legend(loc="upper left")

    text = (
        f"R²={r2:.3f}\n"
        f"RMSE={rmse:.2e}\n"
        f"MAE={mae:.2e}\n"
        f"sMAPE={smape:.3f}"
    )
    ax.text(
        0.98, 0.02, text,
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.8", alpha=0.85),
    )

    # If standalone call, keep your original save/show behavior.
    if created_fig:
        fig.tight_layout()
        out_path = os.path.join(plot_dir, f"calibration_curve_{dataset_category}.png")
        fig.savefig(out_path, dpi=300)
        plt.show()

        # Optional log-x version (kept intact; only meaningful for standalone use)
        if use_log_x:
            mp = (bin_gt_mean > 0) & (bin_pred_mean > 0)
            if np.any(mp):
                x = np.log10(bin_gt_mean[mp] + eps)
                yv = np.log10(bin_pred_mean[mp] + eps)
                yq25 = np.log10(bin_pred_q25[mp] + eps)
                yq75 = np.log10(bin_pred_q75[mp] + eps)
                lo2 = float(min(x.min(), yv.min()))
                hi2 = float(max(x.max(), yv.max()))

                fig, ax2 = plt.subplots()
                ax2.fill_between(x, yq25, yq75, alpha=0.18, label=f"{dataset_category} IQR (log10)", color=main_color)
                ax2.plot(x, yv,
                         # marker="o",
                         linewidth=1.5, label=f"{dataset_category} mean (log10)", color=main_color)
                ax2.plot([lo2, hi2], [lo2, hi2], linewidth=1.5, label="Ideal (ŷ=y) (log10)", color=ideal_color)

                ax2.set_xlabel("log10(Mean GT radius)")
                ax2.set_ylabel("log10(Pred radius)")
                ax2.set_title(f"Calibration curve ({dataset_category}, log10)")
                ax2.legend(loc="upper left")

                ax2.text(
                    0.98, 0.02, text,
                    transform=ax2.transAxes,
                    va="bottom",
                    ha="right",
                    fontsize=9,
                    bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.8", alpha=0.85),
                )

                fig.tight_layout()
                out_path2 = os.path.join(plot_dir, f"calibration_curve_{dataset_category}_log10.png")
                fig.savefig(out_path2, dpi=300)
                plt.show()

    return metrics

# LLM Generated Inference Script.
@torch.inference_mode()
def run_inference(
        model: torch.nn.Module,
        cfg,
        best_ckpt_path: str,
        device: torch.device,
        test_dataset: torch.utils.data.Dataset,
        save_predictions_path: str,
):
    """
    Inference metrics focused on *meaningful* evaluation under heterogeneous target scales.

    We intentionally REMOVE plain MAPE because it explodes when y≈0 (very thin edges).

    Reported metrics (with ideal-case bounds):
      - RMSE, MAE:
          ideal best = 0.0, no fixed upper bound
      - NRMSE_mean = RMSE / mean(|y|):
          ideal best = 0.0, no fixed upper bound (≈1 means error ~ mean magnitude)
      - NRMSE_std = RMSE / std(y):
          ideal best = 0.0, no fixed upper bound (≈1 means error ~ std)
      - sMAPE = mean(2|e| / (|y|+|yhat|+eps)):
          ideal best = 0.0, theoretical upper bound ≈ 2.0
      - R^2 (mean baseline):
          ideal best = 1.0, can be negative, upper bound = 1.0
      - RMSLE on log1p (clipped at 0):
          ideal best = 0.0, no fixed upper bound (scale-robust, stable near 0)
      - nMAE_tau and nRMSE_tau with denom=max(|y|, tau):
          ideal best = 0.0, no fixed upper bound (tau prevents thin-edge blowups)

    Also prints per-quantile-bin metrics + balanced (macro-over-bins) summaries:
      bins by target quantiles: [0-50%], [50-90%], [90-99%], [99-100%]
    """
    map_loc = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, best_val_loss = load_regression_model_and_optimizer(
        model=model,
        name=best_ckpt_path,
        optimizer=None,
        scheduler=None,
        map_location=map_loc,
    )

    model.to(device)
    model.eval()

    eps = 1e-8
    os.makedirs(save_predictions_path, exist_ok=True)

    # Collect all valid edges so quantiles + bin metrics are computed on the *entire* test set
    all_pred_valid = []
    all_target_valid = []

    pbar = tqdm(range(len(test_dataset)), desc="Test Inference", dynamic_ncols=False)
    with torch.no_grad():
        for idx in pbar:
            sample = test_dataset[idx]
            N = sample["point_cloud"].shape[0]
            E = sample["edge_attr"].shape[0]

            batch = {
                "point_cloud": sample["point_cloud"].unsqueeze(0),
                "node_padding_mask": torch.zeros(1, N, dtype=torch.bool),
                "edge_index": sample["edge_index"].unsqueeze(0),
                "edge_padding_mask": torch.zeros(1, E, dtype=torch.bool),
                "edge_attr": sample["edge_attr"].unsqueeze(0),
            }

            pred, target, edge_padding_mask = forward_pass(
                model=model, data_dict=batch, device=device, cfg=cfg
            )

            valid_mask = ~edge_padding_mask
            pred_valid = pred[valid_mask].float()
            target_valid = target[valid_mask].float()

            all_pred_valid.append(pred_valid.detach().cpu())
            all_target_valid.append(target_valid.detach().cpu())

            # Optional progress indicator: per-sample MSE (not a final metric)
            err = pred_valid - target_valid
            sse = torch.sum(err * err).item()
            n = int(target_valid.numel())
            batch_mse = sse / max(n, 1)
            pbar.set_postfix({"batch_mse": f"{batch_mse:.6f}"})

            # Save VTP with predicted edge radius (unchanged behavior)
            filename = sample["filename"]
            base_filename = os.path.basename(filename)
            pred_path = os.path.join(save_predictions_path, base_filename.replace(".vtp", "_pred.vtp"))
            gt_path = os.path.join(save_predictions_path, base_filename.replace(".vtp", "_gt.vtp"))

            edge_index_2E = sample["edge_index"].t().contiguous()  # [2,E]
            save_as_vtp(sample["point_cloud"], edge_index_2E, pred.squeeze(0).detach().cpu().numpy(), pred_path)
            save_as_vtp(sample["point_cloud"], edge_index_2E, sample["edge_attr"].detach().cpu().numpy(), gt_path)

    # ---- Compute global metrics ----
    if len(all_target_valid) == 0:
        print("[Test] No valid edges found.")
        return {}

    y = torch.cat(all_target_valid, dim=0).numpy()
    yhat = torch.cat(all_pred_valid, dim=0).numpy()

    err = yhat - y
    abs_err = np.abs(err)

    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_err))

    mean_abs_y = float(np.mean(np.abs(y)))
    std_y = float(np.std(y))  # population std

    nrmse_mean = rmse / max(mean_abs_y, eps)   # ideal best = 0.0
    nrmse_std = rmse / max(std_y, eps)         # ideal best = 0.0

    # sMAPE: ideal best = 0.0, upper bound ≈ 2.0
    smape = float(np.mean(2.0 * abs_err / (np.abs(y) + np.abs(yhat) + eps)))

    # R^2: ideal best = 1.0, upper bound = 1.0 (can be negative)
    mean_y = float(np.mean(y))
    sse = float(np.sum(err * err))
    sst = float(np.sum((y - mean_y) * (y - mean_y)))
    r2 = float("nan") if sst <= 0 else float(1.0 - (sse / sst))

    # RMSLE (log1p space): ideal best = 0.0
    # Clip radii to >=0 because radii are physically non-negative.
    y_clip = np.maximum(y, 0.0)
    yhat_clip = np.maximum(yhat, 0.0)
    rmsle = float(np.sqrt(np.mean((np.log1p(yhat_clip) - np.log1p(y_clip)) ** 2)))

    # Normalized per-edge errors with tau-floor to avoid thin-edge blowups:
    # ideal best = 0.0
    tau = float(np.quantile(np.abs(y), 0.01))  # 1st percentile of |y|
    tau = max(tau, eps)
    denom = np.maximum(np.abs(y), tau)

    nmae_tau = float(np.mean(abs_err / denom))
    nrmse_tau = float(np.sqrt(np.mean((err / denom) ** 2)))

    # ---- Quantile-bin metrics (heterogeneity check) ----
    q50, q90, q99 = [float(x) for x in np.quantile(y, [0.50, 0.90, 0.99])]
    bin_edges = [-np.inf, q50, q90, q99, np.inf]
    bin_names = ["q0_50", "q50_90", "q90_99", "q99_100"]

    bin_report = {}
    rmse_list, mae_list, smape_list, nmae_tau_list, rmsle_list = [], [], [], [], []

    for i, name in enumerate(bin_names):
        lo = bin_edges[i]
        hi = bin_edges[i + 1]

        if i == 0:
            mask = (y <= hi)
        else:
            mask = (y > lo) & (y <= hi)

        cnt = int(mask.sum())
        if cnt == 0:
            rmse_i = mae_i = smape_i = nmae_tau_i = rmsle_i = float("nan")
            rel_mae_median_i = float("nan")
            med_y = float("nan")
        else:
            y_i = y[mask]
            yhat_i = yhat[mask]
            err_i = yhat_i - y_i
            abs_err_i = np.abs(err_i)

            rmse_i = float(np.sqrt(np.mean(err_i * err_i)))  # ideal best = 0.0
            mae_i = float(np.mean(abs_err_i))                # ideal best = 0.0
            smape_i = float(np.mean(2.0 * abs_err_i / (np.abs(y_i) + np.abs(yhat_i) + eps)))  # best 0, <=2
            denom_i = np.maximum(np.abs(y_i), tau)
            nmae_tau_i = float(np.mean(abs_err_i / denom_i))  # ideal best = 0.0

            # per-bin median-relative MAE (interpretable % scale):
            med_y = float(np.median(np.abs(y_i)))
            rel_mae_median_i = float(mae_i / max(med_y, eps))  # ideal best = 0.0

            # per-bin RMSLE (log1p):
            y_i_clip = np.maximum(y_i, 0.0)
            yhat_i_clip = np.maximum(yhat_i, 0.0)
            rmsle_i = float(np.sqrt(np.mean((np.log1p(yhat_i_clip) - np.log1p(y_i_clip)) ** 2)))  # best 0.0

        bin_report[name] = {
            "count": cnt,
            "lo": float(lo),
            "hi": float(hi),
            "rmse": rmse_i,
            "mae": mae_i,
            "smape": smape_i,
            "nmae_tau": nmae_tau_i,
            "rel_mae_median": rel_mae_median_i,
            "median_abs_y": med_y,
            "rmsle": rmsle_i,
        }
        rmse_list.append(rmse_i)
        mae_list.append(mae_i)
        smape_list.append(smape_i)
        nmae_tau_list.append(nmae_tau_i)
        rmsle_list.append(rmsle_i)

    # Balanced (macro-over-bins) summaries (ignore empty bins):
    def _finite_mean(xs):
        xs = [x for x in xs if np.isfinite(x)]
        return float(np.mean(xs)) if len(xs) > 0 else float("nan")

    balanced_rmse = _finite_mean(rmse_list)      # ideal best = 0.0
    balanced_mae = _finite_mean(mae_list)        # ideal best = 0.0
    balanced_smape = _finite_mean(smape_list)    # ideal best = 0.0, <=2
    balanced_nmae_tau = _finite_mean(nmae_tau_list)  # ideal best = 0.0
    balanced_rmsle = _finite_mean(rmsle_list)    # ideal best = 0.0

    # ---- Print results (only meaningful metrics) ----
    print(f"[Checkpoint] Loaded best ckpt: {best_ckpt_path}")
    print(f"[Checkpoint] best_val_loss stored in ckpt: {best_val_loss:.6f}")

    # Absolute metrics (best = 0)
    print(f"[Test] RMSE:  {rmse:.6e}   # ideal: 0.0")
    print(f"[Test] MAE:   {mae:.6e}   # ideal: 0.0")

    # Descriptive stats + normalized metrics (best = 0)
    print(f"[Test] mean(|y|): {mean_abs_y:.6e} | std(y): {std_y:.6e}")
    print(f"[Test] NRMSE_mean: {nrmse_mean:.6f}   # ideal: 0.0 (no fixed upper bound)")
    print(f"[Test] NRMSE_std:  {nrmse_std:.6f}   # ideal: 0.0 (no fixed upper bound)")

    # Robust relative metric (bounded)
    print(f"[Test] sMAPE:      {smape:.6f}   # ideal: 0.0, upper bound ~2.0")

    # R2 (best=1, upper=1, can be negative)
    print(f"[Test] R^2 (mean baseline): {r2:.6f}   # ideal: 1.0, upper bound: 1.0")

    # Log-space metric (best=0)
    print(f"[Test] RMSLE(log1p): {rmsle:.6f}   # ideal: 0.0")

    # Tau-normalized metrics (best=0)
    print(f"[Test] tau (1st pct |y|): {tau:.6e}")
    print(f"[Test] nMAE_tau: {nmae_tau:.6f}   # ideal: 0.0 (no fixed upper bound)")
    print(f"[Test] nRMSE_tau:{nrmse_tau:.6f}   # ideal: 0.0 (no fixed upper bound)")

    # Heterogeneity bins + balanced summaries
    print(f"[Test] Target quantiles: q50={q50:.6e}, q90={q90:.6e}, q99={q99:.6e}")
    print(f"[Test] BalancedRMSE:     {balanced_rmse:.6e}   # ideal: 0.0")
    print(f"[Test] BalancedMAE:      {balanced_mae:.6e}   # ideal: 0.0")
    print(f"[Test] BalancedsMAPE:    {balanced_smape:.6f}   # ideal: 0.0, upper ~2.0")
    print(f"[Test] BalancedRMSLE:    {balanced_rmsle:.6f}   # ideal: 0.0")
    print(f"[Test] BalancednMAE_tau: {balanced_nmae_tau:.6f}   # ideal: 0.0")

    for k in ["q0_50", "q50_90", "q90_99", "q99_100"]:
        r = bin_report[k]
        print(
            f"[Test] Bin {k:>7} | count={r['count']:>8d} | "
            f"RMSE={r['rmse']:.6e} | MAE={r['mae']:.6e} | sMAPE={r['smape']:.6f} | "
            f"nMAE_tau={r['nmae_tau']:.6f} | relMAE/median={r['rel_mae_median']:.6f} | "
            f"RMSLE={r['rmsle']:.6f} | range=({r['lo']:.6e}, {r['hi']:.6e}]"
        )

    print(f"[Test] Saved predictions to: {save_predictions_path}")

    return {
        "rmse": rmse,
        "mae": mae,
        "mean_abs_y": mean_abs_y,
        "std_y": std_y,
        "nrmse_mean": nrmse_mean,
        "nrmse_std": nrmse_std,
        "smape": smape,
        "r2": r2,
        "rmsle_log1p": rmsle,
        "tau": tau,
        "nmae_tau": nmae_tau,
        "nrmse_tau": nrmse_tau,
        "q50": q50,
        "q90": q90,
        "q99": q99,
        "balanced_rmse": balanced_rmse,
        "balanced_mae": balanced_mae,
        "balanced_smape": balanced_smape,
        "balanced_rmsle_log1p": balanced_rmsle,
        "balanced_nmae_tau": balanced_nmae_tau,
        "bin_report": bin_report,
        "best_val_loss_ckpt": best_val_loss,
        "total_edges": int(y.shape[0]),
        "num_samples": len(test_dataset),
    }

########################################
# End-to-end runner: build splits, train, test
def run_train_val_test(dataset_category,
                       model,
                       cfg,
                       resume_ckpt=None,
                       best_ckpt_path=None,
                       save_predictions_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dataset_category in list(category_id_to_name.values()), f"Invalid dataset_category '{dataset_category}'. Must be one of {list(category_id_to_name.values())}."
    test_dataset = RadiusDataset(cfg=cfg, split="test", dataset_category=dataset_category)
    set_reproducible_seed(42)
    if best_ckpt_path is None:
        # Datasets (your structure already has split-specific pkl lists)
        train_dataset = RadiusDataset(cfg=cfg, split="train", dataset_category=dataset_category)
        val_dataset = RadiusDataset(cfg=cfg, split="val", dataset_category=dataset_category)

        # Dataloaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=cfg.radius_pred_configs.training.batch_size,
            shuffle=True,
            num_workers=cfg.radius_pred_configs.training.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=radius_collate_fn,
            drop_last=False,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=cfg.radius_pred_configs.training.batch_size,
            shuffle=False,
            num_workers=cfg.radius_pred_configs.training.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=radius_collate_fn,
            drop_last=False,
        )
        # Train -> best ckpt path
        best_ckpt_path = train_model(
            model=model,
            num_epochs=cfg.radius_pred_configs.training.epochs,
            device=device,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            cfg=cfg,
            resume_ckpt=resume_ckpt,
            dataset_category=dataset_category,
        )
        print(f"Best ckpt saved at {best_ckpt_path}")

    # Test inference
    run_inference(
        model=model,
        cfg=cfg,
        best_ckpt_path=best_ckpt_path,  # The dataset category is already encoded in the ckpt name, so the same ckpt can be used for inference.
        device=device,
        test_dataset=test_dataset,
        save_predictions_path=save_predictions_path,
    )


if __name__ == "__main__":
    model = TransformerEdgeRegressor(
        dim=384,
        number_of_heads=6,
        dim_head=64,
        depth=4,
        mlp_ratio=4.0,
        dropout=0.0,
    )
    # Wandb setup
    wandb.init(
        name="property_prediction",
        project="property_prediction",
        mode="disabled",
        dir="./wandb",
        # resume="allow" if resume_ckpt is not None else None,
    )
    # print the number of trainable parameters.
    print(f"Number of trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    cfg = load_config()
    run_train_val_test(model=model,
                       cfg=cfg,
                       resume_ckpt=None,
                       #best_ckpt_path=os.path.join(cfg.radius_pred_configs.training.ckpt_loc, "best_model_pas.pth"),
                       save_predictions_path=cfg.radius_pred_configs.training.result_save_dir,
                       dataset_category="costa")
    dataset_category_display_name_dict = {
        "airway": "Airway",
        "pas": "Pulmonary",
        "costa": "Costa",
        "pulmonayAV": "Pulmonary-AV"
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()

    # One combined plot directory for the manuscript figure
    plot_dir = os.path.join(cfg.radius_pred_configs.training.result_save_dir, "calibration_grid")
    os.makedirs(plot_dir, exist_ok=True)

    for i, (dataset_category, display_name) in enumerate(dataset_category_display_name_dict.items()):
        test_dataset = RadiusDataset(cfg=cfg, split="test", dataset_category=dataset_category)

        plot_calibration_curve_only(
            model=model,
            cfg=cfg,
            device=device,
            best_ckpt_path=os.path.join(cfg.radius_pred_configs.training.ckpt_loc,
                                        f"best_model_{dataset_category}.pth"),
            test_dataset=test_dataset,
            plot_dir=plot_dir,
            dataset_category=display_name,
            ax=axes[i],  # <-- plot into subplot
            use_log_x=False,  # keep as before
        )

    # Make layout nice and save a single combined figure
    fig.tight_layout()
    out_path = os.path.join(plot_dir, "calibration_curves_2x2.png")
    fig.savefig(out_path, dpi=300)
    plt.show()
