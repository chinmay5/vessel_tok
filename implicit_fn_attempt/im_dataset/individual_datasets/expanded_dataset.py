import os

import torch

from environment_setup import PROJECT_ROOT_DIR, load_config
from implicit_fn_attempt.im_dataset.individual_datasets.AbstractDataset import AbstractVesselDataset, \
    custom_collate_function
from utils.dataset_utils import dataset_dict, get_expanded_dataset_name
from utils.file_utils import load_pickle


class ExpandedDataset(AbstractVesselDataset):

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
        super(ExpandedDataset, self).__init__()
        self.cfg = cfg
        self.split = split

        all_datasets = cfg.im_configs.dataset.additional_datasets
        self.base_dataset = all_datasets[0]
        self.additional_datasets = all_datasets[1:]
        print(f"Base dataset: {self.base_dataset}, Additional datasets: {' '.join(self.additional_datasets)}")

        # We create the instance of the base dataset
        self.base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
        # Next, we check what is the base dataset

        self.data = load_pickle(
            os.path.join(self.base_location, f"{split}_{self.base_dataset}_files.pkl"))  # train_im_files.pkl
        # If it is the train split, we need to load the additional datasets.
        # The base dataset is the one used for evaluation.
        # We do not touch its validation and test splits.
        if split == "train":
            print(f"Original train dataset length: {len(self.data)}")
            for dataset_iden in self.additional_datasets:
                assert dataset_iden in dataset_dict.values(), f"Dataset identifier {dataset_iden} not found in dataset_dict."
                # We need to create an "all" split for the additional datasets
                additional_data = load_pickle(os.path.join(self.base_location, f"all_{dataset_iden}_files.pkl"))
                self.data.extend(additional_data)
            print(f"Updated train dataset length: {len(self.data)}")

        self.sampling_points = sampling_points
        self.category_iden = get_expanded_dataset_name(cfg=cfg)
        self.is_diffusion_dataset = is_diffusion_dataset
        self.use_eager = use_eager
        self.surface_band = surface_band
        # Invoke bootstrap function for shared responsibilities.
        self.bootstrap_elements()


def create_expanded_dataloaders(cfg, batch_size=None, is_diffusion_dataset=False):
    train_dataset = ExpandedDataset(cfg=cfg,
                                    split="train",
                                    sampling_points=cfg.im_configs.dataset.sampling_points,
                                    surface_band=cfg.im_configs.dataset.surface_band,
                                    is_diffusion_dataset=is_diffusion_dataset,
                                    use_eager=cfg.im_configs.training.use_eager,
                                    )
    val_dataset = ExpandedDataset(cfg=cfg,
                                  split="val",
                                  sampling_points=cfg.im_configs.dataset.sampling_points,
                                  surface_band=cfg.im_configs.dataset.surface_band,
                                  is_diffusion_dataset=is_diffusion_dataset,
                                  use_eager=cfg.im_configs.training.use_eager,
                                  )
    test_dataset = ExpandedDataset(cfg=cfg,
                                   split="test",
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
                                                   collate_fn=custom_collate_function,
                                                   batch_size=cfg.im_configs.training.batch_size if batch_size is None else batch_size,
                                                   shuffle=True,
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
    return train_dataloader, val_dataloader, test_dataloader, None


if __name__ == "__main__":
    # Test the dataset
    cfg = load_config()
    dataset = ExpandedDataset(cfg=cfg,
                              split="val",
                              sampling_points=4000,
                              surface_band=0.05)

    print(dataset.category_iden)

    sample = dataset[0]
    print(f"Val Dataset length: {len(dataset)}")
    print(sample["point_cloud"].shape)
    print(sample["sampled_points"].shape)
    print(sample["distance_field"].shape)
    print(sample["occupancy_labels"].shape)
    print(sample["category"].shape)
    cfg = load_config()
    dataloader, _, _, _ = create_expanded_dataloaders(cfg=cfg)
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
        if (~data["padding_mask"]).sum(dim=1).min() == 0:
            print("There are some points with padding mask as False. This should not happen.")
            print(data["filename"])
    # Let us compute some statistics on the dataset
    dataset = ExpandedDataset(cfg=cfg,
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
    # Results for the RW and Laplacian positional encodings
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
