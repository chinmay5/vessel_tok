import os

import torch
from torch.utils.data import Dataset

from environment_setup import PROJECT_ROOT_DIR, load_config
from implicit_fn_attempt.im_dataset.individual_datasets.AbstractDataset import AbstractVesselDataset, \
    custom_collate_function
from utils.file_utils import load_pickle


class HiPasDataset(AbstractVesselDataset):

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
        super(HiPasDataset, self).__init__()
        self.cfg = cfg
        self.split = split
        self.base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
        data_1 = load_pickle(os.path.join(self.base_location, f"{split}_hipas_artery_files.pkl"))  # train_im_files.pkl
        data_2 = load_pickle(os.path.join(self.base_location, f"{split}_hipas_vein_files.pkl"))  # train_im_files.pkl
        self.data = data_1 + data_2
        self.sampling_points = sampling_points
        self.category_iden = "hipas"
        self.is_diffusion_dataset = is_diffusion_dataset
        self.surface_band = surface_band
        self.use_eager = use_eager
        # Invoke boostrap function for shared responsibilities.
        self.bootstrap_elements()


class PulmonaryDataset(AbstractVesselDataset):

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
        super(PulmonaryDataset, self).__init__()
        self.cfg = cfg
        self.split = split
        self.base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
        data1 = load_pickle(os.path.join(self.base_location, f"{split}_pv_artery_files.pkl"))  # train_im_files.pkl
        data2 = load_pickle(os.path.join(self.base_location, f"{split}_pv_vein_files.pkl"))  # train_im_files.pkl
        self.data = data1 + data2
        self.sampling_points = sampling_points
        self.category_iden = "pulmonary"
        self.is_diffusion_dataset = is_diffusion_dataset
        self.surface_band = surface_band
        self.use_eager = use_eager
        # Invoke boostrap function for shared responsibilities.
        self.bootstrap_elements()



def create_pulmonary_dataloaders(cfg, batch_size=None, is_diffusion_dataset=False):
    print("Pulmonary datasets not created for smart sampling yet.")
    train_dataset = PulmonaryDataset(cfg=cfg,
                                   split="train",
                                   sampling_points=cfg.im_configs.dataset.sampling_points,
                                   surface_band=cfg.im_configs.dataset.surface_band,
                                   is_diffusion_dataset=is_diffusion_dataset,
                                   use_eager=cfg.im_configs.training.use_eager,
                                   )
    val_dataset = PulmonaryDataset(cfg=cfg,
                             split="val",
                             sampling_points=cfg.im_configs.dataset.sampling_points,
                             surface_band=cfg.im_configs.dataset.surface_band,
                             is_diffusion_dataset=is_diffusion_dataset,
                             use_eager=cfg.im_configs.training.use_eager,
                             )
    test_dataset = PulmonaryDataset(cfg=cfg,
                              split="test",
                              surface_band=cfg.im_configs.dataset.surface_band,
                              sampling_points=cfg.im_configs.dataset.sampling_points,
                              is_diffusion_dataset=is_diffusion_dataset,
                              use_eager=cfg.im_configs.training.use_eager,
                              )
    all_dataset = PulmonaryDataset(cfg=cfg,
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



def create_hipas_dataloaders(cfg, batch_size=None, is_diffusion_dataset=False):
    print("Pulmonary datasets not created for smart sampling yet.")
    train_dataset = HiPasDataset(cfg=cfg,
                                   split="train",
                                   sampling_points=cfg.im_configs.dataset.sampling_points,
                                   surface_band=cfg.im_configs.dataset.surface_band,
                                   is_diffusion_dataset=is_diffusion_dataset,
                                   use_eager=cfg.im_configs.training.use_eager,
                                   )
    val_dataset = HiPasDataset(cfg=cfg,
                             split="val",
                             sampling_points=cfg.im_configs.dataset.sampling_points,
                             surface_band=cfg.im_configs.dataset.surface_band,
                             is_diffusion_dataset=is_diffusion_dataset,
                             use_eager=cfg.im_configs.training.use_eager,
                             )
    test_dataset = HiPasDataset(cfg=cfg,
                              split="test",
                              surface_band=cfg.im_configs.dataset.surface_band,
                              sampling_points=cfg.im_configs.dataset.sampling_points,
                              is_diffusion_dataset=is_diffusion_dataset,
                              use_eager=cfg.im_configs.training.use_eager,
                              )
    all_dataset = HiPasDataset(cfg=cfg,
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
    cfg = load_config()
    dataset = PulmonaryDataset(cfg=cfg,
                                            split="val",
                                            sampling_points=4000,
                                            surface_band=0.05)

    sample = dataset[0]
    print(f"Train Dataset length: {len(dataset)}")
    print(sample["point_cloud"].shape)
    print(sample["sampled_points"].shape)
    print(sample["distance_field"].shape)
    print(sample["occupancy_labels"].shape)
    print(sample["category"].shape)
    cfg = load_config()
    _, dataloader, _, _ = create_pulmonary_dataloaders(cfg=cfg)
    for data in dataloader:
        print(data["distance_field"].shape)
        print(data["point_cloud"].shape)
        print(data["padding_mask"].shape)
        print(data["padding_mask"])
        print(data["filename"])
        print(data["category"])
        print(data["category"].shape)
        print(data["rw_pos_encoding"].shape)
        print(data["lap_pos_encoding"].shape)
    # Let us compute some statistics on the dataset
    dataset = HiPasDataset(cfg=cfg,
                                            split="train",
                                            sampling_points=4000,
                                            surface_band=0.15)
    num_points_arr = []
    distance_field_arr = []
    rw_vals, lap_vals = [], []
    for idx in range(len(dataset)):
        num_points_arr.append(dataset[idx]["point_cloud"].shape[0])
        distance_field_arr.extend(dataset[idx]["distance_field"].tolist())
        rw_vals.extend(dataset[idx]["rw_pos_encoding"].tolist())
        lap_vals.extend(dataset[idx]["lap_pos_encoding"].tolist())
    # Now, we compute various statistics
    import seaborn as sns
    import matplotlib.pyplot as plt
    import numpy as np

    num_pts_numpy = np.asarray(num_points_arr)
    print(f"Mean = {num_pts_numpy.mean():.2f}")
    print(f"Median = {np.median(num_pts_numpy):.2f}")
    print(f"Mode = {np.bincount(num_pts_numpy).argmax()}")
    print(f"Min = {num_pts_numpy.min()}")
    print(f"Max = {num_pts_numpy.max()}")
    print("--" * 40)
    print(f"Min = {np.min(distance_field_arr):.2f}")
    print(f"Max = {np.max(distance_field_arr):.2f}")
    # Looking at the graph position encoding distribution
    rw_vals = np.asarray(rw_vals)
    lap_vals = np.asarray(lap_vals)
    print(
        f"RW Positional Encoding - Min: {rw_vals.min():.2f}, Max: {rw_vals.max():.2f}, Mean: {rw_vals.mean():.2f}, Std: {rw_vals.std():.2f}")
    print(
        f"Laplacian Positional Encoding - Min: {lap_vals.min():.2f}, Max: {lap_vals.max():.2f}, Mean: {lap_vals.mean():.2f}, Std: {lap_vals.std():.2f}")
    # Plotting the distribution
    fig, ax = plt.subplots(nrows=1, ncols=2)
    sns.histplot(num_pts_numpy, bins=100, kde=True, ax=ax[0])
    ax[0].set_title("Number of points in the point cloud")
    ax[0].set_xlabel("Number of points")
    ax[0].set_ylabel("Frequency")
    sns.histplot(distance_field_arr, bins=100, kde=True, ax=ax[1])
    ax[1].set_title("Distance field values")
    ax[1].set_xlabel("Distance field values")
    ax[1].set_ylabel("Frequency")
    plt.tight_layout()
    plt.show()
