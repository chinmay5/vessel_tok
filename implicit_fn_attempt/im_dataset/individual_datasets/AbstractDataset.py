import copy
import math
from collections import defaultdict
import warnings, re

from torch.nn.utils.rnn import pad_sequence

# Ignroing the sparse tensor warning
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="Sparse CSR tensor support is in beta state"
)
from typing import Dict, List, Tuple, Any

import numpy as np
import os
import re
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from environment_setup import load_config, PAD_TOKEN, get_label_from_cateogory_name
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp, rotate_point_cloud, \
    surface_occupancy_sampling, get_segment_endpoints_and_kd_tree, \
    flip_augmentation

class AbstractVesselDataset(Dataset):
    def __init__(self):
        super(AbstractVesselDataset, self).__init__()


    def bootstrap_elements(self):
        # The functions that should be executed for all the subclasses
        self.filename_to_mesh_dict = self.create_aux_dict()
        self.kd_trees = self.build_all_kd_trees()
        self.segment_kd_trees = self.build_all_segment_kd_trees()
        # Keeping the value in memory so that it is not computed everytime
        self.occupancy_radius = self.cfg.im_configs.training.occupancy_radius
        print(f"Using occupancy radius of {self.occupancy_radius} for occupancy sampling.")
        # Check if we need to use the precomputed distance field for faster training
        self.precomputed_field = False
        is_ablate_pseudo_rad = self.cfg.im_configs.training.ablate_pseudo_rad_effects
        # For now, we enforce that if we are ablating pseudo-radius effects, we must use precomputed GT distance field
        if is_ablate_pseudo_rad:
            assert self.cfg.im_configs.training.use_precomputed_gt_distance, "Precomputed GT distance field must be used when ablating pseudo-radias effects."
        if self.cfg.im_configs.training.use_precomputed_gt_distance:
            print("Using precomputed distance field for faster training.")
            grid_resolution = cfg.im_configs.training.num_points_per_axis_sampling
            if is_ablate_pseudo_rad:
                self.npz_base_path = os.path.join(cfg.setup.MC_MESH_PATH, "occupancy",
                                                  f"resolution_{grid_resolution}",
                                                  f"_occ_radius_{self.occupancy_radius}",
                                                  "sampled_points")
            else:
                self.npz_base_path = os.path.join(cfg.setup.MC_MESH_PATH, "occupancy",
                                                  f"resolution_{grid_resolution}",
                                                  "sampled_points")
            print(f"Loading precomputed distance field from: {self.npz_base_path}")
            self.pre_computed_cache = self.build_precomputed_df_cache()
            self.precomputed_field = True


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename = self.data[idx]  # The graph filename
        filename = os.path.basename(filename)
        # graph = self.filename_to_mesh_dict[filename].copy(deep=True)
        # To speed things up, a fast shallow copy of the meta data
        graph = self.filename_to_mesh_dict[filename]
        points = copy.deepcopy(graph.points)

        rotation_matrix, com, isotropic_translation, flip_axis = np.eye(3), np.mean(points, axis=0), np.zeros(
            shape=(3,)), None
        if self.split == "train" and self.cfg.im_configs.training.use_data_augmentation and (not self.precomputed_field or self.is_diffusion_dataset):
            # NOTE:
            # print("Augmentation applied")
            # The augmentation order is important. The occupancy/distance code is tightly coupled with the augmentation order.
            # Rotate the point cloud
            points, rotation_matrix, com = rotate_point_cloud(points)
            # Some random scaling
            isotropic_translation = np.random.normal(loc=0, scale=0.001, size=(3,))  # Small random perturbation
            points += isotropic_translation  # Some random translation
            points, flip_axis = flip_augmentation(points)  # Random flip

        all_mesh_points = torch.as_tensor(points, dtype=torch.float32)

        sampled_points, distance_field, occupancy_labels, num_surface_samples = np.empty([0, 1]), np.empty(
            [0, 1]), np.empty([0, 1]), 100
        P0, P1 = self.segment_kd_trees[filename]["P0"], self.segment_kd_trees[filename]["P1"]

        # Compute the sampling on the fly
        if not self.is_diffusion_dataset:
            if self.precomputed_field:
                entry = self.pre_computed_cache[filename]
                vol_points = entry["vol_points"]  # torch.float32 [Nv,3]
                vol_label = entry["vol_label"]  # torch.float32 [Nv]
                near_points = entry["near_points"]  # [Nn,3]
                near_label = entry["near_label"]  # [Nn]
                # Uniform volume part
                nv = entry["n_vol"]
                pts_vol = min(self.sampling_points // 2, nv)
                idx_vol = torch.randperm(nv)[:pts_vol]
                vol_points = vol_points.index_select(0, idx_vol)
                vol_label = vol_label.index_select(0, idx_vol)

                nn = entry["n_near"]
                knear_pts = min(self.sampling_points // 2, nn)
                idx_near = torch.randperm(nn)[:knear_pts]
                near_points = near_points[idx_near, :]  # .index_select(0, idx_near)
                near_label = near_label[idx_near]  # .index_select(0, idx_near)

                sampled_points = torch.cat([vol_points, near_points], dim=0)
                occupancy_labels = torch.cat([vol_label, near_label], dim=0)

                # === Augmentation (Torch-only) ===
                if self.split == "train" and self.cfg.im_configs.training.use_data_augmentation:
                    # print("Using random rotation augmentation")
                    R = self.get_rotation_matrix(angle_range=(-15.0, 15.0))
                    # sanity (optional): R @ R^T ≈ I
                    assert torch.allclose(R @ R.T, torch.eye(3),
                                          atol=1e-7), f"Rotation matrix should be orthogonal.\n Value is {R @ R.T}"
                    # Apply
                    points, tangent = all_mesh_points[:, :3], all_mesh_points[:, 3:6]
                    points = points @ R.T
                    sampled_points = sampled_points @ R.T
                    tangent = tangent @ R.T
                    tangent_normalized = torch.nn.functional.normalize(tangent, dim=-1, eps=1e-12)
                    all_mesh_points = torch.cat([points, tangent_normalized, all_mesh_points[:, 6:]], dim=1)
            else:
                sampled_points, occupancy_labels, P0, P1, num_surface_samples = (
                    surface_occupancy_sampling(points=points,
                                               num_samples=self.sampling_points,
                                               kd_tree=self.kd_trees[filename],
                                               tree_segs=self.segment_kd_trees[filename]["tree_seg"],
                                               P0=P0,
                                               P1=P1,
                                               surface_band=self.surface_band,
                                               rotation_matrix=rotation_matrix,
                                               com=com,
                                               isotropic_translation=isotropic_translation,
                                               use_eager=self.use_eager,
                                               flip_axis=flip_axis,
                                               occupancy_radius=self.occupancy_radius))
        return {
            "point_cloud": torch.as_tensor(all_mesh_points, dtype=torch.float32),
            "sampled_points": torch.as_tensor(sampled_points, dtype=torch.float32),
            "distance_field": torch.as_tensor(distance_field, dtype=torch.float32),
            "occupancy_labels": torch.as_tensor(occupancy_labels, dtype=torch.float32),
            "filename": filename,
            "category": torch.tensor(self.get_category_label_from_filename(filename=filename), dtype=torch.long),
            "P0": torch.as_tensor(P0, dtype=torch.float32),
            "P1": torch.as_tensor(P1, dtype=torch.float32),
            "midpoint": torch.as_tensor((P0 + P1) * 0.5, dtype=torch.float32),
            "num_surface_samples": torch.tensor(num_surface_samples, dtype=torch.long),
        }

    def create_aux_dict(self):
        """
        This function shall load all the mesh files in memory so that the IO can be reduced
        :return:
        """
        filename_to_mesh_dict = {}
        for filename in self.data:
            filename = os.path.basename(filename)
            filename_to_mesh_dict[filename] = load_scaled_vtp(
                os.path.join(self.cfg.setup.ALL_CENTERLINES_PATH, filename))
        return filename_to_mesh_dict

    def build_all_kd_trees(self):
        kd_trees = {}
        for filename in self.data:
            filename = os.path.basename(filename)
            mesh = load_scaled_vtp(os.path.join(self.cfg.setup.ALL_CENTERLINES_PATH, filename))
            kd_trees[filename] = cKDTree(mesh.points)
        return kd_trees

    def build_all_segment_kd_trees(self):
        segment_kd_trees = defaultdict(dict)
        for filename in self.data:
            filename = os.path.basename(filename)
            mesh = load_scaled_vtp(os.path.join(self.cfg.setup.ALL_CENTERLINES_PATH, filename))
            P0, P1, tree_seg = get_segment_endpoints_and_kd_tree(mesh=mesh)
            segment_kd_trees[filename]["tree_seg"] = tree_seg
            segment_kd_trees[filename]["P0"] = P0
            segment_kd_trees[filename]["P1"] = P1
        return segment_kd_trees

    @staticmethod
    def get_category_label_from_filename(filename):
        # Another utility function to extract the category label from the filename
        def get_name_from_alphanumeric(filename):
            # ^           start of string
            # ([A-Za-z]+) capture one or more letters
            # (?=\d*$)    only if followed by zero or more digits until end
            m = re.match(r'^([A-Za-z]+)(?=\d*$)', filename)
            return m.group(1) if m else None  # fall back to whole string if no match

        label = get_name_from_alphanumeric(filename.split("_")[0].lower())
        if label is None:
            raise ValueError(f"Invalid filename {filename} for category label extraction.")
        return get_label_from_cateogory_name(label)

    def build_precomputed_df_cache(self):
        data_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        for fp in self.data:
            vtp_filename = os.path.basename(fp)
            npz_filename = vtp_filename.replace(".vtp", ".npz")
            point_path = os.path.join(self.npz_base_path, npz_filename)

            # Load once
            with np.load(point_path) as data:
                # Do not share memory else it leads to read bugs.
                # Mental Note: Never ever never should I ever never use shared memory for loading data.
                # It leads to bugs that are very hard to debug.
                # For instance here, the index_select caused things to fail silently.
                # So, always make a copy of the data.
                vol_points = torch.tensor(data["vol_points"], dtype=torch.float32)  # copies
                near_points = torch.tensor(data["near_points"], dtype=torch.float32)
                surface = torch.tensor(data["surface_points"], dtype=torch.float32)
                vol_label = torch.tensor((data["vol_sdf"] <= 0), dtype=torch.float32).reshape(-1)
                near_label = torch.tensor((data["near_sdf"] <= 0), dtype=torch.float32).reshape(-1)

            # Precompute category once
            category_id = self.get_category_label_from_filename(vtp_filename)

            data_cache[vtp_filename] = {
                "vol_points": vol_points,
                "vol_label": vol_label,
                "near_points": near_points,
                "near_label": near_label,
                "surface": surface,
                "n_vol": int(vol_points.shape[0]),
                "n_near": int(near_points.shape[0]),
                "n_surface": int(surface.shape[0]),
                "category_id": category_id,
            }
        return data_cache

    @staticmethod
    def get_rotation_matrix(angle_range):
        # 1) Random Euler angles for X, Y, Z axes
        # 1) Sample random Euler angles for X, Y, Z rotations
        angles_deg = np.random.uniform(low=angle_range[0], high=angle_range[1], size=3)
        angles = angles_deg * (math.pi / 180.0)
        cx, sx = np.cos(angles[0]), np.sin(angles[0])
        cy, sy = np.cos(angles[1]), np.sin(angles[1])
        cz, sz = np.cos(angles[2]), np.sin(angles[2])
        # 2) Build the three rotation matrices
        Rx = np.array([[1, 0, 0],
                       [0, cx, -sx],
                       [0, sx, cx]])
        Ry = np.array([[cy, 0, sy],
                       [0, 1, 0],
                       [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0],
                       [sz, cz, 0],
                       [0, 0, 1]])
        # 3) Combine them: first Rx, then Ry, then Rz
        rotation_matrix = Rz @ Ry @ Rx
        return torch.as_tensor(rotation_matrix, dtype=torch.float32)


# The custom collate function
cfg = load_config()


def custom_collate_function(batch):
    """
    Efficient collate for variable-length graph/point-cloud batches.

  - Padding: True where entries are PAD (i.e., *invalid*).
    """
    # ---- Basic batch/meta ----
    B = len(batch)

    # ---- Gather variable-length fields (lists of tensors) ----
    pts_list      = [b['point_cloud']      for b in batch]             # [Ni, 3], float32

    P0_list       = [b['P0']       for b in batch]                     # [Si, 3], float32
    P1_list       = [b['P1']       for b in batch]                     # [Si, 3], float32
    midpoint_list = [b['midpoint'] for b in batch]                     # [Si, 3], float32

    # sampled_pc information
    # sampled_pc_list = [b['sampled_pc'] for b in batch]  # [M, 3], float32

    # lengths (on device for mask building)
    node_lengths = torch.as_tensor([t.size(0) for t in pts_list], dtype=torch.long)
    seg_lengths  = torch.as_tensor([t.size(0) for t in P0_list], dtype=torch.long)
    # sampled_pc_lengths = torch.as_tensor([t.size(0) for t in sampled_pc_list], dtype=torch.long)

    max_num_nodes      = int(node_lengths.max().item()) if B > 0 else 0
    target_segment_sz  = int(seg_lengths.max().item())  if B > 0 else 0
    #max_sampled_pc     = int(sampled_pc_lengths.max().item()) if B > 0 else 0

    # ---- Pad variable-length tensors (batch_first) ----
    # Use the same PAD_TOKEN as in your original code.
    padded_point_cloud = pad_sequence(pts_list, batch_first=True, padding_value=PAD_TOKEN)           # [B, maxN, 3]

    padded_P0          = pad_sequence(P0_list,       batch_first=True, padding_value=PAD_TOKEN)      # [B, maxS, 3]
    padded_P1          = pad_sequence(P1_list,       batch_first=True, padding_value=PAD_TOKEN)      # [B, maxS, 3]
    padded_midpoints   = pad_sequence(midpoint_list, batch_first=True, padding_value=PAD_TOKEN)      # [B, maxS, 3]

    # Including sampled_pc based on the efficient graph-tok idea.
    # padded_sampled_pc = pad_sequence(sampled_pc_list, batch_first=True, padding_value=PAD_TOKEN)      # [B, maxM, 3]

    # ---- Masks (vectorized; no Python loops) ----
    # True where PAD for point clouds / segments
    ar_nodes = torch.arange(max_num_nodes)
    padding_mask = ar_nodes.unsqueeze(0).expand(B, -1) >= node_lengths.unsqueeze(1)

    ar_segs = torch.arange(target_segment_sz)
    segment_padding_mask = ar_segs.unsqueeze(0).expand(B, -1) >= seg_lengths.unsqueeze(1)

    # ---- Fixed-size fields (simple stacks) ----
    sampled_points     = torch.stack([b['sampled_points']     for b in batch], dim=0)
    distance_field     = torch.stack([b['distance_field']     for b in batch], dim=0)
    occupancy_labels   = torch.stack([b['occupancy_labels']   for b in batch], dim=0)
    category           = torch.stack([b['category']           for b in batch], dim=0)
    num_surface_samples= torch.stack([b['num_surface_samples']for b in batch], dim=0)
    filename           = [b['filename'] for b in batch]  # leave as list (as in original)

    # ---- Return dict (matches original keys/semantics) ----
    return {
        'point_cloud': padded_point_cloud,                      # [B, maxN, 3]
        'padding_mask': padding_mask,                           # [B, maxN], True where PAD
        'sampled_points': sampled_points,
        'distance_field': distance_field,
        'occupancy_labels': occupancy_labels,
        'filename': filename,
        'category': category,
        'P0': padded_P0,                                        # [B, maxS, 3]
        'P1': padded_P1,                                        # [B, maxS, 3]
        'segment_padding_mask': segment_padding_mask,           # [B, maxS], True where PAD
        'midpoint': padded_midpoints,                           # [B, maxS, 3]
        "num_surface_samples": num_surface_samples,
    }


# The ShapeNet like dataset
class AbstractShapeNetLikeDataset(Dataset):
    def __init__(self, cfg, transform=None, sampling=True, seed=None,
                 num_samples=2048, return_surface=True, surface_sampling=True, pc_size=2048, replica=16):
        super(AbstractShapeNetLikeDataset, self).__init__()
        target_type_dir = "occupancy"
        grid_resolution = cfg.im_configs.training.num_points_per_axis_sampling
        self.npz_base_path = os.path.join(cfg.setup.MC_MESH_PATH, target_type_dir, f"resolution_{grid_resolution}", "sampled_points")
        self.cfg = cfg
        self.transform = transform
        self.sampling = sampling
        self.num_samples = num_samples // 2 # Half are near surface, half are uniform
        self.return_surface = return_surface
        self.surface_sampling = surface_sampling
        self.pc_size = pc_size
        self.replica = replica


    def bootstrap(self):
        self.cache = self.build_cache()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        vtp_filename = os.path.basename(self.files[idx])
        entry = self.cache[vtp_filename]
        # Cache is fine.
        surface = entry["surface"]  # torch.float32 [Ns,3]
        vol_points = entry["vol_points"]  # torch.float32 [Nv,3]
        vol_label = entry["vol_label"]   # torch.float32 [Nv]
        # Use denormalize function to get back to actual world coordinates
        if self.split == 'train':
            near_points = entry["near_points"]  # [Nn,3]
            near_label = entry["near_label"]    # [Nn]
        category_id = entry["category_id"]
        # === Sampling ===
        if self.return_surface and self.surface_sampling:
            ns = entry["n_surface"]
            pts_surface = min(self.pc_size, ns)
            # Without replacement fast path
            idx_surf = torch.randperm(ns)[:pts_surface]
            surface = surface.index_select(0, idx_surf)

        if self.sampling:
            # Uniform volume part
            nv = entry["n_vol"]
            pts_vol = min(self.num_samples, nv)
            idx_vol = torch.randperm(nv)[:pts_vol]
            vol_points = vol_points.index_select(0, idx_vol)
            vol_label = vol_label.index_select(0, idx_vol)

            if self.split == 'train':
                nn = entry["n_near"]
                knear_pts = min(self.num_samples, nn)
                idx_near = torch.randperm(nn)[:knear_pts]
                near_points = near_points[idx_near, :] #.index_select(0, idx_near)
                near_label = near_label[idx_near] #.index_select(0, idx_near)

        if self.split == 'train':
            points = torch.cat([vol_points, near_points], dim=0)
            labels = torch.cat([vol_label, near_label], dim=0)
        else:
            points = vol_points
            labels = vol_label

        # === Augmentation (Torch-only) ===
        if self.split == "train" and self.cfg.im_configs.training.use_data_augmentation:
            # print("Using random rotation augmentation")
            R = self.get_rotation_matrix(angle_range=(-15.0, 15.0))
            # sanity (optional): R @ R^T ≈ I
            assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-7), f"Rotation matrix should be orthogonal.\n Value is {R @ R.T}"
            # Apply
            surface = surface @ R.T
            points = points @ R.T
        return {
            "point_cloud": surface,                          # [K,3] float32
            "sampled_points": points,                        # [M,3] float32
            "occupancy_labels": labels,                      # [M]   float32
            "category": torch.tensor(category_id, dtype=torch.long),
            "padding_mask": torch.zeros(surface.shape[0], dtype=torch.bool),
            "filename": vtp_filename,
        }

    # ------------------------------
    # Build an actually useful cache
    # ------------------------------
    def build_cache(self):
        data_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        for fp in self.files:
            vtp_filename = os.path.basename(fp)
            npz_filename = vtp_filename.replace(".vtp", ".npz")
            point_path = os.path.join(self.npz_base_path, npz_filename)

            # Load once
            with np.load(point_path) as data:
                # Do not share memory else it leads to read bugs.
                # Mental Note: Never ever never should I ever never use shared memory for loading data.
                # It leads to bugs that are very hard to debug.
                # For instance here, the index_select caused things to fail silently.
                # So, always make a copy of the data.
                vol_points = torch.tensor(data["vol_points"], dtype=torch.float32)  # copies
                near_points = torch.tensor(data["near_points"], dtype=torch.float32)
                surface = torch.tensor(data["surface_points"], dtype=torch.float32)
                vol_label = torch.tensor((data["vol_sdf"] <= 0), dtype=torch.float32).reshape(-1)
                near_label = torch.tensor((data["near_sdf"] <= 0), dtype=torch.float32).reshape(-1)

            # Precompute category once
            category_id = self.get_category_label_from_filename(vtp_filename)

            data_cache[vtp_filename] = {
                "vol_points": vol_points,
                "vol_label": vol_label,
                "near_points": near_points,
                "near_label": near_label,
                "surface": surface,
                "n_vol": int(vol_points.shape[0]),
                "n_near": int(near_points.shape[0]),
                "n_surface": int(surface.shape[0]),
                "category_id": category_id,
            }
        return data_cache

    # @staticmethod
    # def denormalize(x_norm: np.ndarray, shifts: np.ndarray, scale: float) -> np.ndarray:
    #     """x_world = x_norm / scale + shifts"""
    #     return (x_norm.astype(np.float32) / float(scale)) + shifts.astype(np.float32)

    @staticmethod
    def get_category_label_from_filename(filename):
        # Another utility function to extract the category label from the filename
        def get_name_from_alphanumeric(filename):
            # ^           start of string
            # ([A-Za-z]+) capture one or more letters
            # (?=\d*$)    only if followed by zero or more digits until end
            m = re.match(r'^([A-Za-z]+)(?=\d*$)', filename)
            return m.group(1) if m else None  # fall back to whole string if no match

        label = get_name_from_alphanumeric(filename.split("_")[0].lower())
        if label is None:
            raise ValueError(f"Invalid filename {filename} for category label extraction.")
        return get_label_from_cateogory_name(label)

    @staticmethod
    def rotate_about_origin(surface, points, angle_range=(-15, 15)):
        rotation_matrix = AbstractShapeNetLikeDataset.get_rotation_matrix(angle_range)
        assert np.allclose(rotation_matrix @ rotation_matrix.T, np.eye(
            3)), f"Rotation matrix should be orthogonal.\n Value is {rotation_matrix @ rotation_matrix.T}"
        # Based on box-centering, the center is assumed to be the origin
        return surface @ rotation_matrix, points @ rotation_matrix

    @staticmethod
    def get_rotation_matrix(angle_range):
        # 1) Random Euler angles for X, Y, Z axes
        # 1) Sample random Euler angles for X, Y, Z rotations
        angles_deg = np.random.uniform(low=angle_range[0], high=angle_range[1], size=3)
        angles = angles_deg * (math.pi / 180.0)
        cx, sx = np.cos(angles[0]), np.sin(angles[0])
        cy, sy = np.cos(angles[1]), np.sin(angles[1])
        cz, sz = np.cos(angles[2]), np.sin(angles[2])
        # 2) Build the three rotation matrices
        Rx = np.array([[1, 0, 0],
                       [0, cx, -sx],
                       [0, sx, cx]])
        Ry = np.array([[cy, 0, sy],
                       [0, 1, 0],
                       [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0],
                       [sz, cz, 0],
                       [0, 0, 1]])
        # 3) Combine them: first Rx, then Ry, then Rz
        rotation_matrix = Rz @ Ry @ Rx
        return torch.as_tensor(rotation_matrix, dtype=torch.float32)
