import os

import numpy as np
import torch
from torch.utils.data import Dataset

from environment_setup import PROJECT_ROOT_DIR, load_config
from implicit_fn_attempt.im_dataset.individual_datasets.AbstractDataset import AbstractVesselDataset, \
    custom_collate_function
from utils.file_utils import load_pickle


class AeroPathWithATMtestIMDataset(AbstractVesselDataset):

    def __init__(self, cfg, split, sampling_points, surface_band,
                 is_diffusion_dataset=False, use_eager=False):
        """
        Dataset for the Centerline implicit function model.
        :param split: train, val, or test
        :param sampling_points: The total number of sampled points to be used for the distance field. Obtained using importance sampling
        """
        super(AeroPathWithATMtestIMDataset, self).__init__()
        self.cfg = cfg
        self.split = split
        self.base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
        self.data = load_pickle(os.path.join(self.base_location, f"{split}_aero_files.pkl"))  # train_im_files.pkl
        print("Always including the ATM test files in the dataset")
        self.data.extend(load_pickle(os.path.join(self.base_location, "test_atm_files.pkl")))
        self.sampling_points = sampling_points
        self.surface_band = surface_band
        self.category_iden = "aero"
        self.is_diffusion_dataset = is_diffusion_dataset
        self.use_eager = use_eager
        # Invoke boostrap function for shared responsibilities.
        self.bootstrap_elements()


def create_aero_path_dataloaders(cfg, batch_size=None, is_diffusion_dataset=False):
    train_dataset = AeroPathWithATMtestIMDataset(cfg=cfg,
                                                 split="train",
                                                 sampling_points=cfg.im_configs.dataset.sampling_points,
                                                 surface_band=cfg.im_configs.dataset.surface_band,
                                                 is_diffusion_dataset=is_diffusion_dataset,
                                                 use_eager=cfg.im_configs.training.use_eager,
                                                 )
    val_dataset = AeroPathWithATMtestIMDataset(cfg=cfg,
                                               split="val",
                                               sampling_points=cfg.im_configs.dataset.sampling_points,
                                               surface_band=cfg.im_configs.dataset.surface_band,
                                               is_diffusion_dataset=is_diffusion_dataset,
                                               use_eager=cfg.im_configs.training.use_eager,
                                               )
    test_dataset = AeroPathWithATMtestIMDataset(cfg=cfg,
                                                split="test",
                                                surface_band=cfg.im_configs.dataset.surface_band,
                                                sampling_points=cfg.im_configs.dataset.sampling_points,
                                                is_diffusion_dataset=is_diffusion_dataset,
                                                use_eager=cfg.im_configs.training.use_eager,
                                                )

    all_dataset = AeroPathWithATMtestIMDataset(cfg=cfg,
                                               split="all",
                                               surface_band=cfg.im_configs.dataset.surface_band,
                                               sampling_points=cfg.im_configs.dataset.sampling_points,
                                               is_diffusion_dataset=is_diffusion_dataset,
                                               use_eager=cfg.im_configs.training.use_eager,
                                               )

    num_workers = cfg.im_configs.training.num_workers
    prefetch_factor = None if num_workers == 0 else 2  # Prefetch batches
    persistent_workers = num_workers > 0  # Keep workers alive between epochs
    train_dataloader = torch.utils.data.DataLoader(train_dataset,
                                                   num_workers=num_workers,
                                                   batch_size=cfg.im_configs.training.batch_size if batch_size is None else batch_size,
                                                   collate_fn=custom_collate_function,
                                                   shuffle=False,
                                                   prefetch_factor=prefetch_factor,
                                                   persistent_workers=persistent_workers,
                                                   pin_memory=True)  # num_workers is 1. Works faster than higher values. Pure magic :)
    val_dataloader = torch.utils.data.DataLoader(val_dataset,
                                                 num_workers=num_workers,
                                                 batch_size=cfg.im_configs.training.batch_size if batch_size is None else batch_size,
                                                 collate_fn=custom_collate_function,
                                                 shuffle=False,
                                                 prefetch_factor=prefetch_factor,
                                                 persistent_workers=persistent_workers,
                                                 pin_memory=True)
    test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=cfg.im_configs.training.batch_size if batch_size is None else batch_size,
                                                  num_workers=num_workers,
                                                  collate_fn=custom_collate_function,
                                                  shuffle=False,
                                                  prefetch_factor=prefetch_factor,
                                                  persistent_workers=persistent_workers,
                                                  pin_memory=True)

    all_dataloader = torch.utils.data.DataLoader(all_dataset,
                                                 batch_size=cfg.im_configs.training.batch_size if batch_size is None else batch_size,
                                                 num_workers=num_workers,
                                                 collate_fn=custom_collate_function,
                                                 shuffle=False,
                                                 persistent_workers=persistent_workers,
                                                 prefetch_factor=prefetch_factor,
                                                 pin_memory=True)
    return train_dataloader, val_dataloader, test_dataloader, all_dataloader


if __name__ == "__main__":
    # Test the dataset
    cfg = load_config()
    dataset = AeroPathWithATMtestIMDataset(cfg=cfg, split="val", sampling_points=4000, surface_band=0.05)

    sample = dataset[0]
    print(f"Val Dataset length: {len(dataset)}")
    print(sample["point_cloud"].shape)
    print(sample["sampled_points"].shape)
    print(sample["distance_field"].shape)
    print(sample["occupancy_labels"].shape)
    print(sample["category"].shape)

    _, dataloader, _, _ = create_aero_path_dataloaders(cfg=cfg)
    for data in dataloader:
        # print(data["distance_field"].shape)
        # print(data["point_cloud"].shape)
        # print(data["padding_mask"].shape)
        # print(data["padding_mask"])
        print(data["filename"])
        print(data["category"])
    # Let us compute some statistics on the dataset
    dataset = AeroPathWithATMtestIMDataset(cfg=cfg, split="train", sampling_points=4000, surface_band=0.15)
    print(f"Train Dataset length: {len(dataset)}")
    num_points_arr = []
    distance_field_arr = []
    for idx in range(len(dataset)):
        num_points_arr.append(dataset[idx]["point_cloud"].shape[0])
        distance_field_arr.extend(dataset[idx]["distance_field"].tolist())
    # Now, we compute various statistics
    import seaborn as sns
    import matplotlib.pyplot as plt

    num_pts_numpy = np.asarray(num_points_arr)
    print(f"Mean = {num_pts_numpy.mean():.2f}")
    print(f"Median = {np.median(num_pts_numpy):.2f}")
    print(f"Mode = {np.bincount(num_pts_numpy).argmax()}")
    print(f"Min = {num_pts_numpy.min()}")
    print(f"Max = {num_pts_numpy.max()}")
    print("--" * 40)
    print(f"Min = {np.min(distance_field_arr):.2f}")
    print(f"Max = {np.max(distance_field_arr):.2f}")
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
