from concurrent.futures import ThreadPoolExecutor

import numpy as np
import os
import torch
from matplotlib import pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde
from skimage.morphology import skeletonize
from timm import optim
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
import nibabel as nib

from diffusion_on_implicit_fn.gnn_baselines.sit_model import SiT_models
from environment_setup import load_config, PROJECT_ROOT_DIR, PAD_TOKEN
from implicit_fn_attempt.im_dataset.sampling_utils import rotate_point_cloud, load_scaled_vtp, \
    get_segment_endpoints_and_kd_tree, point_to_graph_distance
from utils.file_utils import load_pickle


#######################################################################
# The dataset code
#######################################################################

class PointCloudDataset(torch.utils.data.Dataset):
    """
    Dataset for training the radius predictor
    """
    def __init__(self, cfg, split, is_atm, use_augmentation=False):
        self.cfg = cfg
        self.use_augmentation = use_augmentation
        self.split = split
        self.base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
        self.data = load_pickle(os.path.join(self.base_location, f"{split}_combined_files.pkl"))  # train/val/test_*.pkl
        # Let us limit to atm and costa samples only.
        print(f"Original length {len(self.data)}")
        if is_atm:
            # Now, we filter the dataset.
            self.data = [x for x in self.data if "atm" in os.path.basename(x).lower()]
        print(f"After filtering length {len(self.data)}")

        self.filename_to_mesh_dict = self.build_filename_to_mesh_dict()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename = self.data[idx]  # The graph filename
        filename = os.path.basename(filename)

        points  = self.filename_to_mesh_dict[filename]
        if self.split == "train" and self.use_augmentation:
            points, rotation_matrix, com = rotate_point_cloud(points)
            isotropic_translation = np.random.normal(loc=0, scale=0.001, size=(3,))
            points += isotropic_translation
            # Random node jitter
            points += np.random.normal(loc=0, scale=0.005, size=points.shape)
        point_cloud = torch.as_tensor(points, dtype=torch.float32)  # [N, 3]

        return {
            "point_cloud": point_cloud,
            "filename": filename,
        }

    def build_filename_to_mesh_dict(self):
        """
        Load all mesh files in memory so that IO can be reduced
        """
        filename_to_mesh_dict = {}
        print("We load samples from only the 512 grid points.")
        base_dir = self.cfg.setup.GT_DISTANCE_FIELD_LOC
        target_type_dir = "occupancy"
        grid_resolution = 512
        base_path = os.path.join(base_dir, target_type_dir, f"resolution_{grid_resolution}")
        # We check if some of the files are not present.
        missing_files = [os.path.join(base_path, os.path.basename(x)) for x in self.data if not os.path.exists(os.path.join(base_path, os.path.basename(x).replace(".vtp", "_pc.npy")))]
        if len(missing_files) > 0:
            print("Some of the files are missing in the distance field directory. Generating them now.")
            GTDistanceField(cfg=self.cfg)._build_ground_truth_field(missing_files=missing_files)

        for filename in self.data:
            filename = os.path.basename(filename)
            raw_points = np.load(
                os.path.join(base_path, filename.replace(".vtp", "_pc.npy"))
            )
            scaled_coords = self.repair_old_skeleton_coords_to_gt_space(raw_points, (grid_resolution, grid_resolution, grid_resolution))
            filename_to_mesh_dict[filename] = self.scale_points_like_pyvista(scaled_coords)
        return filename_to_mesh_dict

    @staticmethod
    def scale_points_like_pyvista(points: np.ndarray, eps: float = 1e-12):
        points = np.asarray(points, dtype=np.float64)

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Expected points of shape (N, 3), got {points.shape}")

        mins = points.min(axis=0)
        maxs = points.max(axis=0)

        center = 0.5 * (mins + maxs)
        half_extents = 0.5 * (maxs - mins)
        scale = float(half_extents.max())

        if scale < eps:
            raise ValueError("Degenerate point cloud: bounding-box scale is zero.")

        scaled_points = (points - center) / scale

        return scaled_points

    @staticmethod
    def repair_old_skeleton_coords_to_gt_space(coords: np.ndarray, shape) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float32)
        shape_arr = np.asarray(shape, dtype=np.float32)

        repaired = -1.0 + (2.0 * shape_arr[None, :] * (coords + 1.0)) / (shape_arr[None, :] - 1.0)
        return repaired.astype(np.float32)


# We need to build the collate function with appropriate padding for the point clouds and targets.
# This is because different samples might have different number of points.
def point_cloud_collate_fn(batch):
    """
    Pads nodes and edges separately.

    Returns:
      point_cloud:       [B, maxN, 3]
      padding_mask: [B, maxN] True where PAD
      filename:          list[str]
    """
    B = len(batch)

    pts_list = [b["point_cloud"] for b in batch]  # [Ni,3]

    node_lengths = torch.as_tensor([t.size(0) for t in pts_list], dtype=torch.long)
    maxN = int(node_lengths.max().item()) if B > 0 else 0

    padded_point_cloud = pad_sequence(pts_list, batch_first=True, padding_value=float(PAD_TOKEN))  # [B,maxN,3]

    # node padding mask
    arN = torch.arange(maxN)
    node_padding_mask = arN.unsqueeze(0).expand(B, -1) >= node_lengths.unsqueeze(1)  # [B,maxN]

    return {
        "point_cloud": padded_point_cloud,
        "padding_mask": node_padding_mask,
        "filename": [b["filename"] for b in batch],
    }

#######################################################################
# The duffusion model and training code
#######################################################################
class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, device="cuda"):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.device = device

        self.beta = self.prepare_noise_schedule().to(device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_pos(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None]
        eps = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * eps, eps

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,))

    def sample(self, model, pos, node_mask):
        model.eval()
        with torch.no_grad():
            x = torch.randn((pos.shape[0], pos.shape[1], pos.shape[2])).to(self.device)
            for i in tqdm(reversed(range(1, self.noise_steps)), position=0, total=self.noise_steps):
                t = (torch.ones(pos.shape[0]) * i).long().to(self.device)
                predicted_noise = model(x, t, node_mask)
                alpha = self.alpha[t][:, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None]
                beta = self.beta[t][:, None, None]
                if i > 1:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)
                x = 1 / torch.sqrt(alpha) * (
                        x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(
                    beta) * noise
        model.train()
        return x


class SelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super(SelfAttention, self).__init__()
        self.mha = nn.MultiheadAttention(embed_dim=hidden_dim, batch_first=True, num_heads=num_heads)
        self.ln = nn.LayerNorm([hidden_dim])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([hidden_dim]),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x, key_padding_mask):
        x_ln = self.ln(x)
        attention_value, _ = self.mha(x_ln, x_ln, x_ln, key_padding_mask=key_padding_mask)
        attention_value = attention_value + x
        attention_value = self.ff_self(attention_value) + attention_value
        return attention_value


class Simple_FC(nn.Module):
    def __init__(self, hidden_dim, n_layers=4, eps=1e-5):
        super(Simple_FC, self).__init__()
        self.eps = eps
        self.hidden_dim = hidden_dim
        spatial_dim = 3
        self.mlp_in = nn.Linear(spatial_dim, hidden_dim)
        mlp_mid, sa, t_emb = [], [], []
        for _ in range(n_layers):
            mlp_mid.append(nn.Sequential(nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)))
            sa.append(SelfAttention(hidden_dim=hidden_dim, num_heads=4))
            t_emb.append(nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)))
        self.mlp_out = nn.Sequential(nn.ReLU(), nn.Linear(hidden_dim, spatial_dim))
        self.mlp_mid = nn.ModuleList(mlp_mid)
        self.sa = nn.ModuleList(sa)
        self.t_emb = nn.ModuleList(t_emb)

    def pos_encoding(self, t, proj_dims):
        inv_freq = 1.0 / (
                10000
                ** (torch.arange(0, proj_dims, 2, device=t.device).float() / proj_dims)
        )
        pos_enc_a = torch.sin(t.repeat(1, proj_dims // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, proj_dims // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, pos, t, node_mask):
        """
        Conditioning made on the latens and their original position
        :param pos: 3d coordinate position
        :param t: timestep
        :param node_mask: mask applied on the node
        :return: noise/velocity prediction
        """
        t = self.pos_encoding(t.unsqueeze(1), self.hidden_dim)
        pos = self.mlp_in(pos)
        for sa, mlp, t_emb in zip(self.sa, self.mlp_mid, self.t_emb):
            pos = mlp(pos) + t_emb(t[:, None])
            pos = sa(pos, key_padding_mask=node_mask)
        pos = self.mlp_out(pos)
        return pos

def perform_coord_wise_kde(coords_synth, coords_real, epoch, args):
    colors = ['g', 'r']
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))
    labels = ['synth', 'real']
    for idx, coords in enumerate([coords_synth, coords_real]):
        x_coords, y_coords, z_coords = coords[:, 0], coords[:, 1], coords[:, 2]
        x_coord_kde = gaussian_kde(x_coords.tolist())
        y_coord_kde = gaussian_kde(y_coords.tolist())
        z_coord_kde = gaussian_kde(z_coords.tolist())
        pts = np.linspace(-1, 1, 2000)
        axes[0].plot(pts, x_coord_kde(pts), label=f"KDE_x_coords_{labels[idx]}", color=colors[idx], alpha=0.5 ** idx)
        axes[0].legend()
        axes[1].plot(pts, y_coord_kde(pts), label=f"KDE_y_coords_{labels[idx]}", color=colors[idx], alpha=0.5 ** idx)
        axes[1].legend()
        axes[2].plot(pts, z_coord_kde(pts), label=f"KDE_z_coords_{labels[idx]}", color=colors[idx], alpha=0.5 ** idx)
        axes[2].legend()
    plt.tight_layout()
    # Save the figure for usage
    os.makedirs(os.path.join(args.save_dir, 'node_diffusion'), exist_ok=True)
    plt.savefig(os.path.join(args.save_dir, 'node_diffusion', f'line_graph_attr_{epoch}.png'), dpi=80)
    plt.show()


class dummy(object):
    def __init__(self):
        super(dummy, self).__init__()

class GTDistanceField:
    """
    This class mediates the computation of various reconstruction metrics.
    It can be extended to include more metrics as needed.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.df_path = self.distance_field_path()
        self.occupancy_threshold = self.cfg.im_configs.training.occupancy_radius
        print(f"Occupancy threshold set to {self.occupancy_threshold}")

    def distance_field_path(self) -> str:
        base_dir = self.cfg.setup.GT_DISTANCE_FIELD_LOC
        target_type_dir = "occupancy"
        df_path = os.path.join(base_dir, target_type_dir, "resolution_512")
        return df_path

    def _build_ground_truth_field(self, missing_files):
        os.makedirs(self.df_path, exist_ok=True)
        print(f"Building Ground truth field at resolution 512 for files {', '.join([os.path.basename(x) for x in missing_files])}")
        grid_resolution = 512
        # --- grid setup ---
        xs = np.linspace(-1, 1, grid_resolution, dtype=np.float32)
        ys = np.linspace(-1, 1, grid_resolution, dtype=np.float32)
        zs = np.linspace(-1, 1, grid_resolution, dtype=np.float32)
        n = grid_resolution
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

        for abs_filename in tqdm(missing_files, total=len(missing_files)):
            # The values are not present. We need to load them explicitly
            filename = os.path.basename(abs_filename)
            graph = load_scaled_vtp(os.path.join(self.cfg.setup.ALL_CENTERLINES_PATH, filename))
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

            labels = (dists <= self.occupancy_threshold)
            labels_3d = labels.reshape((n, n, n))
            affine = np.eye(4, dtype=np.float32)
            # Save as uint8 to minimize RAM/disk; nibabel will memmap when reloading
            img = nib.Nifti1Image(labels_3d.astype(np.uint8, copy=False), affine)
            nib.save(img,
                     os.path.join(self.distance_field_path(), filename.replace(".vtp", ".nii.gz")))

            # The skeletonization operation
            l, h, w = labels_3d.shape[0: 3]
            dx, dy, dz = 1 / l, 1 / h, 1 / w
            skel = skeletonize(labels_3d)
            skeleton_coords = np.argwhere(skel)
            skeleton_coords = skeleton_coords * np.array([dx, dy, dz])[None, :] + np.array([-1, -1, -1])[None, :]
            # Save the precomputed point cloud for Chamfer (float32)
            np.save(os.path.join(self.distance_field_path(), filename.replace(".vtp", "_pc.npy")),
                    np.asarray(skeleton_coords, dtype=np.float32, order="C"))

    def validate_distance_field(self, prediction_files):
        # We check if all the required files of the dataset are present in the distance field directory
        missing_files = []
        for abs_filename in tqdm(prediction_files):
            filename = os.path.basename(abs_filename)
            # We only need the skeleton files

            if not os.path.exists(os.path.join(self.df_path, filename)):
                missing_files.append(filename)
        if len(missing_files) > 0:
            print(f"Missing distance field files for: {', '.join(missing_files)}")
            raise ValueError(
                "DF computed for different dataset or resolution. Please re-run the distance field generation.")
        print("Found the distance field. No need to generate again. Proceeding with the evaluation.")


def train(args, cfg):
    device = args.device
    os.makedirs(args.save_dir, exist_ok=True)
    train_dataset = PointCloudDataset(cfg=cfg, split="train", is_atm=True)
    val_dataset = PointCloudDataset(cfg=cfg, split="val", is_atm=True)

    # Dataloaders
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=point_cloud_collate_fn,
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=point_cloud_collate_fn,
        drop_last=False,
    )
    diffusion = Diffusion(device=device, noise_steps=args.noise_steps)
    model = SiT_models['SiT-T'](in_channels=3).to(device) #Simple_FC(hidden_dim=args.hidden_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()
    l = len(train_dataloader)
    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        epoch_loss = ctr = 0
        print(f"Starting epoch {epoch}:")
        pbar = tqdm(train_dataloader)
        for i, train_data_dict in enumerate(pbar):
            centerline_pos, centerline_mask = train_data_dict['point_cloud'].to(device), train_data_dict['padding_mask'].to(device)
            t = diffusion.sample_timesteps(centerline_pos.shape[0]).to(device)
            x_t, noise = diffusion.noise_pos(centerline_pos, t)
            predicted_noise = model(x_t, t, centerline_mask)
            mse_loss = mse(noise * (~centerline_mask).unsqueeze(-1), predicted_noise * (~centerline_mask).unsqueeze(-1))
            loss = mse_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix(MSE=loss.item())
            epoch_loss += loss.item()
            ctr += 1
        if epoch % 50 == 49:
            with torch.no_grad():
                sampled_positions, actual_positions = [], []
                model.eval()
                vl = val_ctr = 0
                for i, val_data_dict in enumerate(val_loader):
                    val_centerline, val_mask = val_data_dict['point_cloud'].to(device), val_data_dict['padding_mask'].to(device)
                    t = diffusion.sample_timesteps(val_centerline.shape[0]).to(device)
                    x_t, noise = diffusion.noise_pos(val_centerline, t)
                    predicted_noise = model(x_t, t, val_mask)
                    val_loss = mse(noise * (~val_mask).unsqueeze(-1), predicted_noise * (~val_mask).unsqueeze(-1))
                    vl += val_loss.item()
                    val_ctr += 1
                    # We sample a few examples to check the KDE plots.
                    sampled_pos = diffusion.sample(model, val_centerline, val_mask)
                    sampled_pos = sampled_pos[~val_mask]
                    sampled_positions.append(sampled_pos.view(-1, 3))
                    true_pos = val_centerline[~val_mask]
                    actual_positions.append(true_pos.view(-1, 3))
                perform_coord_wise_kde(torch.cat(sampled_positions), torch.cat(actual_positions), epoch=epoch, args=args)
                if vl < best_val_loss:
                    torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model.pt'))
                    print(f"VAL epoch {epoch} finished. Loss = {vl / val_ctr:.4f}")
                    best_val_loss = vl
            # Putting model back to training
            model.train()
        total_loss = epoch_loss / ctr
        torch.save(model.state_dict(), os.path.join(args.save_dir, "last_model.pt"))

@torch.inference_mode()
def inference(args, cfg, num_samples):
    import pyvista as pv
    device = args.device
    train_dataset = PointCloudDataset(cfg=cfg, split="train", is_atm=True)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=point_cloud_collate_fn,
        drop_last=False,
    )
    dest_dir = os.path.join(args.save_dir, 'sampled_pointclouds')
    os.makedirs(dest_dir, exist_ok=True)
    diffusion = Diffusion(device=device, noise_steps=args.noise_steps)
    model = SiT_models['SiT-T'](in_channels=3).to(device) #Simple_FC(hidden_dim=args.hidden_dim).to(device)
    model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_model.pt')))
    model.to(device)
    sampled_positions, actual_positions = [], []
    model.eval()

    with torch.no_grad():
        for idx, train_dict in enumerate(train_dataloader):
            train_centerline, train_mask = train_dict['point_cloud'].to(device), train_dict['padding_mask'].to(device)
            assert train_centerline.shape[0] == 1, "Batch size should be 1 for inference."
            # We use the train samples just to infer the number of nodes.
            sampled_pos = diffusion.sample(model, train_centerline, train_mask)
            sampled_pos = sampled_pos[~train_mask]
            sampled_positions.append(sampled_pos.view(-1, 3))
            true_pos = train_centerline[~train_mask]
            actual_positions.append(true_pos.view(-1, 3))
            # Let us also save the resulting point clouds.
            cloud = pv.PolyData(sampled_pos.cpu().numpy())
            cloud.save(os.path.join(dest_dir, f"sample_{idx}.vtp"))
            if idx == num_samples:
                print("Finished sampling required number of point clouds.")
                break
        perform_coord_wise_kde(torch.cat(sampled_positions), torch.cat(actual_positions), epoch='best_val', args=args)


def launch():
    import argparse
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    args.run_name = "DDPM_Centerlines"
    args.epochs = 100
    args.batch_size = 64
    args.hidden_dim = 256
    args.noise_steps = 1000
    args.device = "cuda"
    args.lr = 3 * 1e-4
    args.weight_decay = 1e-4
    args.save_dir = "/mnt/dog/common_model_checkpoints/diffusion_baseline/"
    cfg = load_config()
    cfg.im_configs.dataset.dataset_type = "combined"
    cfg.im_configs.training.use_precomputed_gt_distance = False  # Should not make any difference here
    # train(args, cfg)
    inference(args, cfg, num_samples=50)


if __name__ == '__main__':
    launch()
