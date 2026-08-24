import os
import torch
from torch.utils.data import Dataset

from environment_setup import PROJECT_ROOT_DIR, load_config
from implicit_fn_attempt.im_dataset.individual_datasets.AbstractDataset import AbstractVesselDataset, \
    custom_collate_function, AbstractShapeNetLikeDataset
from utils.file_utils import load_pickle


class ATMDataset(AbstractVesselDataset):

    def __init__(self, cfg, split, sampling_points, surface_band,
                 is_diffusion_dataset=False, use_eager=False):
        """
        Dataset for the Centerline implicit function model.
        :param split: train, val, or test
        :param sampling_points: The total number of sampled points to be used for the distance field. Obtained using importance sampling
        :param all_points: If True, do not subsample the point cloud. This is useful for debugging.
        :param use_cache: If True, use the cache to speed up the FPS sampling. Faster training.
        :param use_approx_distance_field: If True, use the approximate distance field. This is faster than kd-tree based distance field.
        """
        super(ATMDataset, self).__init__()
        self.cfg = cfg
        self.split = split
        self.base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
        self.data = load_pickle(os.path.join(self.base_location, f"{split}_atm_files.pkl"))  # train_im_files.pkl
        self.sampling_points = sampling_points
        self.category_iden = "atm"
        self.is_diffusion_dataset = is_diffusion_dataset
        self.surface_band = surface_band
        self.use_eager = use_eager
        # Invoke boostrap function for shared responsibilities.
        self.bootstrap_elements()


class ATMShapeNetLikeDataset(AbstractShapeNetLikeDataset):

    def __init__(self, cfg, split, transform=None):

        super(ATMShapeNetLikeDataset, self).__init__(cfg=cfg, transform=transform)
        self.split = split
        self.base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
        self.files = load_pickle(os.path.join(self.base_location, f"{split}_atm_files.pkl"))  # train_im_files.pkl
        self.bootstrap()


def create_atm_dataloaders(cfg, batch_size=None, is_diffusion_dataset=False):
    if cfg.im_configs.training.is_baseline:
        print("Using baseline method")
        train_dataset = ATMShapeNetLikeDataset(cfg=cfg, split="train")
        val_dataset = ATMShapeNetLikeDataset(cfg=cfg, split="val")
        test_dataset = ATMShapeNetLikeDataset(cfg=cfg, split="test")
        all_dataset = ATMShapeNetLikeDataset(cfg=cfg, split="all")
        collate_fn = None # Using the baseline collate function
    else:
        train_dataset = ATMDataset(cfg=cfg,
                                   split="train",
                                   sampling_points=cfg.im_configs.dataset.sampling_points,
                                   surface_band=cfg.im_configs.dataset.surface_band,
                                   is_diffusion_dataset=is_diffusion_dataset,
                                   use_eager=cfg.im_configs.training.use_eager,
                                   )
        val_dataset = ATMDataset(cfg=cfg,
                                 split="val",
                                 sampling_points=cfg.im_configs.dataset.sampling_points,
                                 surface_band=cfg.im_configs.dataset.surface_band,
                                 is_diffusion_dataset=is_diffusion_dataset,
                                 use_eager=cfg.im_configs.training.use_eager,
                                 )
        test_dataset = ATMDataset(cfg=cfg,
                                  split="test",
                                  surface_band=cfg.im_configs.dataset.surface_band,
                                  sampling_points=cfg.im_configs.dataset.sampling_points,
                                  is_diffusion_dataset=is_diffusion_dataset,
                                  use_eager=cfg.im_configs.training.use_eager,
                                  )
        all_dataset = ATMDataset(cfg=cfg,
                                  split="all",
                                  surface_band=cfg.im_configs.dataset.surface_band,
                                  sampling_points=cfg.im_configs.dataset.sampling_points,
                                  is_diffusion_dataset=is_diffusion_dataset,
                                  use_eager=cfg.im_configs.training.use_eager,
                                  )
        collate_fn = custom_collate_function
    num_workers = cfg.im_configs.training.num_workers
    prefetch_factor = None if num_workers == 0 else 2  # Prefetch batches
    persistent_workers = num_workers > 0  # Keep workers alive between epochs
    train_dataloader = torch.utils.data.DataLoader(train_dataset,
                                                   num_workers=num_workers,
                                                   collate_fn=collate_fn,
                                                   batch_size=cfg.im_configs.training.batch_size if batch_size is None else batch_size,
                                                   shuffle=True,
                                                   prefetch_factor=prefetch_factor,
                                                   persistent_workers=persistent_workers,
                                                   pin_memory=True)  # num_workers is 1. Works faster than higher values. Pure magic :)
    val_dataloader = torch.utils.data.DataLoader(val_dataset,
                                                 num_workers=num_workers,
                                                 batch_size=cfg.im_configs.training.batch_size if batch_size is None else batch_size,
                                                 collate_fn=collate_fn,
                                                 shuffle=False,
                                                 prefetch_factor=prefetch_factor,
                                                 persistent_workers=persistent_workers,
                                                 pin_memory=True)
    test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=cfg.im_configs.training.batch_size if batch_size is None else batch_size,
                                                  num_workers=num_workers,
                                                  collate_fn=collate_fn,
                                                  shuffle=False,
                                                  prefetch_factor=prefetch_factor,
                                                  persistent_workers=persistent_workers,
                                                  pin_memory=True)
    all_dataloader = torch.utils.data.DataLoader(all_dataset,
                                                  batch_size=cfg.im_configs.training.batch_size if batch_size is None else batch_size,
                                                  num_workers=num_workers,
                                                  collate_fn=collate_fn,
                                                  shuffle=False,
                                                  prefetch_factor=prefetch_factor,
                                                  persistent_workers=persistent_workers,
                                                  pin_memory=True)
    return train_dataloader, val_dataloader, test_dataloader, all_dataloader


if __name__ == "__main__":
    # Test the dataset
    # Now, we compute various statistics
    import seaborn as sns
    import matplotlib.pyplot as plt
    import numpy as np
    cfg = load_config()
    dataset = ATMDataset(cfg=cfg,
                         split="train",
                         sampling_points=4000,
                         surface_band=0.05)
    #
    # sample = dataset[0]
    # print(f"Val Dataset length: {len(dataset)}")
    # print(sample["point_cloud"].shape)
    # print(sample["sampled_points"].shape)
    # print(sample["distance_field"].shape)
    # print(sample["occupancy_labels"].shape)
    # print(sample["category"].shape)
    # cfg = load_config()
    # dataloader, _, _, _ = create_atm_dataloaders(cfg=cfg)
    # for data in dataloader:
    #     print(data["distance_field"].shape)
    #     print(data["point_cloud"].shape)
    #     print(data["padding_mask"].shape)
    #     print(data["padding_mask"])
    #     print(data["filename"])
    #     print(data["category"])
    #     print(data["category"].shape)
    #     print(data["rw_pos_encoding"].shape)
    #     print(data["lap_pos_encoding"].shape)
    #     print(data["idx_local_k"].shape)
    #     print(data["idx_local_k"])
    #     print(data["kp_dist_k"].shape)
    #     print(data["collated_edge_info"])
    #     if (~data["padding_mask"]).sum(dim=1).min() == 0:
    #         print("There are some points with padding mask as False. This should not happen.")
    #         print(data["filename"])
    # # Let us compute some statistics on the dataset
    # dataset = ATMDataset(cfg=cfg,
    #                      split="train",
    #                      sampling_points=4000,
    #                      surface_band=0.15)
    # num_points_arr = []
    # distance_field_arr = []
    # rw_vals, lap_vals = [], []
    # for idx in range(len(dataset)):
    #     num_points_arr.append(dataset[idx]["point_cloud"].shape[0])
    #     distance_field_arr.extend(dataset[idx]["distance_field"].tolist())
    #     rw_vals.extend(dataset[idx]["rw_pos_encoding"].tolist())
    #     lap_vals.extend(dataset[idx]["lap_pos_encoding"].tolist())
    #
    # num_pts_numpy = np.asarray(num_points_arr)
    # print(f"Mean = {num_pts_numpy.mean():.2f}")
    # print(f"Median = {np.median(num_pts_numpy):.2f}")
    # print(f"Mode = {np.bincount(num_pts_numpy).argmax()}")
    # print(f"Min = {num_pts_numpy.min()}")
    # print(f"Max = {num_pts_numpy.max()}")
    # print("--" * 40)
    # print(f"Min df = {np.min(distance_field_arr):.4f}")
    # print(f"Max df = {np.max(distance_field_arr):.4f}")
    # # Results for the RW and Laplacian positional encodings
    # rw_vals = np.asarray(rw_vals)
    # lap_vals = np.asarray(lap_vals)
    # print(f"RW Positional Encoding - Min: {rw_vals.min():.2f}, Max: {rw_vals.max():.2f}, Mean: {rw_vals.mean():.2f}, Std: {rw_vals.std():.2f}")
    # print(f"Laplacian Positional Encoding - Min: {lap_vals.min():.2f}, Max: {lap_vals.max():.2f}, Mean: {lap_vals.mean():.2f}, Std: {lap_vals.std():.2f}")
    # # Plotting the distribution
    # fig, ax = plt.subplots(nrows=1, ncols=2)
    # sns.histplot(num_pts_numpy, bins=100, kde=True, ax=ax[0])
    # ax[0].set_title("Number of points in the point cloud")
    # ax[0].set_xlabel("Number of points")
    # ax[0].set_ylabel("Frequency")
    # sns.histplot(distance_field_arr, bins=100, kde=True, ax=ax[1])
    # ax[1].set_title("Distance field values")
    # ax[1].set_xlabel("Distance field values")
    # ax[1].set_ylabel("Frequency")
    # plt.tight_layout()
    # plt.show()

    # Some utilities
    import pyvista as pv
    from typing import Optional


    def _to_np(x: torch.Tensor) -> np.ndarray:
        return x.detach().cpu().numpy().astype(np.float32, copy=False)


    def _make_vertex_polydata(points: np.ndarray) -> pv.PolyData:
        """Build a VTK PolyData with explicit vertex cells so ParaView shows points."""
        n = points.shape[0]
        pd = pv.PolyData(points)
        verts = np.c_[np.ones(n, dtype=np.int64), np.arange(n, dtype=np.int64)].ravel()
        pd.verts = verts
        return pd


    def save_pointclouds_vtp(
            surface_pts_t: torch.Tensor,  # [Ns,3]
            sample_pts_t: torch.Tensor,  # [Nm,3]
            sample_sdf_t: torch.Tensor,  # [Nm]
            out_combined: str = "points_both.vtp",
            out_surface: Optional[str] = None,
            out_sample: Optional[str] = None,
            surface_rgb=(0, 160, 255),  # nice cyan for surface
            sample_rgb=(255, 96, 0),  # orange for samples
            # NEW: optional normals
            surface_tangents: Optional[torch.Tensor] = None,  # [Ns,3]
            surface_curvature_t: Optional[torch.Tensor] = None,  # [Ns]
    ):
        # --- to numpy
        surface_pts = _to_np(surface_pts_t)  # (Ns,3)
        sample_pts = _to_np(sample_pts_t)  # (Nm,3)
        sample_sdf = _to_np(sample_sdf_t).reshape(-1)  # (Nm,)

        assert surface_pts.shape[1] == 3 and sample_pts.shape[1] == 3, "Points must be (N,3)."
        assert sample_pts.shape[0] == sample_sdf.shape[0], "sample_pts and sample_sdf size mismatch."

        Ns, Nm = surface_pts.shape[0], sample_pts.shape[0]

        # --- normals to numpy (optional)
        if surface_tangents is not None:
            surface_t = _to_np(surface_tangents).astype(np.float32)
            assert surface_t.shape == (Ns, 3), "tangents must be (Ns,3)"

        # Curvature information as well
        if surface_curvature_t is not None:
            surface_curvature_t = _to_np(surface_curvature_t).astype(np.float32).reshape(Ns)

        # --- combined cloud
        all_pts = np.concatenate([surface_pts, sample_pts], axis=0).astype(np.float32)
        pd_all = _make_vertex_polydata(all_pts)

        # set_id: 0 = surface, 1 = samples
        set_id = np.concatenate([np.zeros(Ns, dtype=np.int32),
                                 np.ones(Nm, dtype=np.int32)], axis=0)
        pd_all["set_id"] = set_id

        # sdf: fill surface entries with NaN so ParaView ignores them when coloring by sdf
        sdf_all = np.concatenate([np.full(Ns, np.nan, dtype=np.float32),
                                  sample_sdf.astype(np.float32)], axis=0)
        pd_all["sdf"] = sdf_all

        # RGB colors per point (uint8), constant per set
        s_rgb = np.tile(np.asarray(surface_rgb, dtype=np.uint8), (Ns, 1))
        m_rgb = np.tile(np.asarray(sample_rgb, dtype=np.uint8), (Nm, 1))
        rgb_all = np.vstack([s_rgb, m_rgb])
        pd_all["RGB"] = rgb_all  # In ParaView: choose "RGB" and uncheck "Map Scalars"

        pd_all.save(out_combined)
        print(f"[OK] wrote {out_combined}  (fields: RGB, set_id, sdf, normals if provided)")

        # --- optional separate files
        if out_surface:
            pd_s = _make_vertex_polydata(surface_pts.astype(np.float32))
            pd_s["RGB"] = s_rgb
            pd_s["set_id"] = np.zeros(Ns, dtype=np.int32)
            if surface_tangents is not None:
                pd_s.point_data["tangents"] = surface_t
            if surface_curvature_t is not None:
                pd_s.point_data["curvature"] = surface_curvature_t
            pd_s.save(out_surface)
            print(f"[OK] wrote {out_surface}")

        if out_sample:
            pd_m = _make_vertex_polydata(sample_pts.astype(np.float32))
            pd_m["RGB"] = m_rgb
            pd_m["set_id"] = np.ones(Nm, dtype=np.int32)
            pd_m["sdf"] = sample_sdf.astype(np.float32)
            pd_m.save(out_sample)
            print(f"[OK] wrote {out_sample}")


    # turning off augmentations for visualization
    # cfg.im_configs.training.use_data_augmentation = False
    # dataset = ATMShapeNetLikeDataset(cfg=cfg, split="train")
    # print(len(dataset))
    # # for idx in range(len(dataset)):
    # idx = 20
    # item = dataset[idx]  # <- single call; one consistent subsample
    # print(item["point_cloud"].shape)
    # print(item["sampled_points"].shape)
    # print(item["occupancy_labels"].shape)
    # print(item["category"])
    # print(f"Filename {item['filename']}")
    # print(item["occupancy_labels"].sum().item(), "points are inside the surface.")

    # save_pointclouds_vtp(
    #     surface_pts_t=item["point_cloud"][:, 0:3],
    #     sample_pts_t=item["sampled_points"],
    #     sample_sdf_t=item["occupancy_labels"],
    #     out_combined="points_both.vtp",
    #     out_surface="points_surface.vtp",
    #     out_sample="points_sample.vtp",
    #     surface_tangents = item["point_cloud"][:, 3:6],
    #     surface_curvature_t = item["point_cloud"][:, 6]
    # )
    cfg.im_configs.training.is_baseline = False
    dataloader, _, _, _ = create_atm_dataloaders(cfg=cfg)
    pc_size = num_samples = 0
    for data in dataloader:
        # print(data["point_cloud"].shape)
        # print(data["sampled_points"].shape)
        # print(data["occupancy_labels"].shape)
        # print(data["category"].shape)
        # print(data["category"])
        # print(data["filename"])
        # break
        pc_size += (~data["padding_mask"]).sum().item()  # B, Nmax
        num_samples += data["padding_mask"].shape[0]
    print(f"Avg point cloud size: {pc_size/num_samples:.2f}")
