import copy
import glob
import os

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from environment_setup import load_config, PROJECT_ROOT_DIR, PAD_TOKEN
from implicit_fn_attempt.im_dataset.sampling_utils import load_unscaled_vtp
from implicit_fn_attempt.im_metrics.compute_recons_metric import ReconstructionMetricMediator
from implicit_fn_attempt.im_training.train_utils import set_reproducible_seed
from implicit_fn_attempt.im_training.train_val import create_im_model, run_chunked_prediction, \
    load_im_model_and_optimizer

cfg = load_config()

#################################################################
# Creating the custom dataset class
#################################################################

class HalfScansDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, dataset_folder):
        self.cfg = cfg
        self.base_location = dataset_folder
        print(f"Loading half scans from: {self.base_location}")
        self.data = glob.glob(os.path.join(self.base_location, "*.vtp"))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename = self.data[idx]  # The graph filename
        filename = os.path.basename(filename)
        # We load the raw point cloud from the cache
        graph = load_unscaled_vtp(os.path.join(self.base_location, filename))
        points = copy.deepcopy(graph.points)
        return {
            "point_cloud": torch.as_tensor(points, dtype=torch.float32),  # [K,3]
            "filename": filename,
        }

def padded_pc_collate_fn(batch):
    """
        Efficient collate for variable-length graph/point-cloud batches.

      - Padding: True where entries are PAD (i.e., *invalid*).
        """
    # ---- Basic batch/meta ----
    B = len(batch)

    # ---- Gather variable-length fields (lists of tensors) ----
    pts_list = [b['point_cloud'] for b in batch]  # [Ni, 3], float32

    node_lengths = torch.as_tensor([t.size(0) for t in pts_list], dtype=torch.long)
    max_num_nodes = int(node_lengths.max().item()) if B > 0 else 0
    padded_point_cloud = pad_sequence(pts_list, batch_first=True, padding_value=PAD_TOKEN)  # [B, maxN, 3]

    # Now we get the MASK tokens
    ar_nodes = torch.arange(max_num_nodes)
    padding_mask = ar_nodes.unsqueeze(0).expand(B, -1) >= node_lengths.unsqueeze(1)

    filename = [b['filename'] for b in batch]  # leave as list (as in original)
    return {
        'point_cloud': padded_point_cloud,  # [B, maxN, 3]
        'padding_mask': padding_mask,  # [B, maxN], True where PAD
        'filename': filename,
    }


def get_dataset_dir(dataset_name) -> str:
    assert dataset_name in ["atm", "topcow", "costa","kidney"], f"Unknown dataset name: {dataset_name}"
    if dataset_name in ["atm", "topcow", "costa"]:
        dataset_folder = os.path.join(PROJECT_ROOT_DIR, "ood_checks", dataset_name, "vtps")
    else:
        dataset_folder = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/vtp_files"
    return dataset_folder

def get_prediction_dir(dataset_name) -> str:
    assert dataset_name in ["atm", "topcow", "costa","kidney"], f"Unknown dataset name: {dataset_name}"
    if dataset_name in ["atm", "topcow", "costa"]:
        pred_dir = os.path.join(PROJECT_ROOT_DIR, "ood_checks", dataset_name, "predictions")
    else:
        pred_dir = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/predictions"
    return pred_dir

# Similar setup for the baseline methods
def get_baseline_dataset_dir(dataset_name) -> str:
    assert dataset_name in ["atm", "topcow", "costa","kidney"], f"Unknown dataset name: {dataset_name}"
    if dataset_name in ["atm", "topcow", "costa"]:
        dataset_folder = os.path.join(PROJECT_ROOT_DIR, "ood_checks", dataset_name, "sdf_values")
    else:
        dataset_folder = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/sdf_values"
    return dataset_folder

def get_baseline_prediction_dir(dataset_name) -> str:
    assert dataset_name in ["atm", "topcow", "costa","kidney"], f"Unknown dataset name: {dataset_name}"
    if dataset_name in ["atm", "topcow", "costa"]:
        pred_dir = os.path.join(PROJECT_ROOT_DIR, "ood_checks", dataset_name, "predictions_baseline")
    else:
        pred_dir = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/predictions_baseline"
    return pred_dir



def create_downstream_dataloaders(cfg, dataset_name, batch_size=None, num_workers=4, persistent_workers=True, prefetch_factor=2):
    dataset_folder = get_dataset_dir(dataset_name)
    test_half_dataset = HalfScansDataset(cfg=cfg, dataset_folder=dataset_folder)

    test_half_dataloader = torch.utils.data.DataLoader(test_half_dataset,
                                                    num_workers=num_workers,
                                                    batch_size=cfg.im_flow_matching.training.batch_size if batch_size is None else batch_size,
                                                    shuffle=False,
                                                    prefetch_factor=prefetch_factor,
                                                    persistent_workers=persistent_workers,
                                                    collate_fn=padded_pc_collate_fn,
                                                    pin_memory=True)
    return test_half_dataloader
###########################################################
# We can create the baseline datasets as well.

class HalfBaselineScansDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, dataset_folder):
        self.cfg = cfg
        self.base_location = dataset_folder
        print(f"Loading half baseline scans from: {self.base_location}")
        self.data = glob.glob(os.path.join(self.base_location, "*.npz"))
        self.pc_size = 2048 # Number of surface points to sample

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename = self.data[idx]  # The graph filename
        # filename = os.path.basename(filename)
        # We load the sampled points
        with np.load(filename) as data:
            surface = torch.tensor(data["surface_points"], dtype=torch.float32)
        ns = len(surface)
        pts_surface = min(self.pc_size, ns)
        # Without replacement fast path
        idx_surf = torch.randperm(ns)[:pts_surface]
        surface = surface.index_select(0, idx_surf)
        return {
            "point_cloud": surface,  # [K,3]
            "filename": os.path.basename(filename).replace(".npz", ".vtp"),
        }


# The same for baseline methods
def create_baseline_downstream_dataloaders(cfg, dataset_name, batch_size=None, num_workers=4, persistent_workers=True, prefetch_factor=2):
    dataset_folder = get_baseline_dataset_dir(dataset_name)
    test_half_baseline_dataset = HalfBaselineScansDataset(cfg=cfg, dataset_folder=dataset_folder)

    test_half_baseline_dataloader = torch.utils.data.DataLoader(test_half_baseline_dataset,
                                                    num_workers=num_workers,
                                                    batch_size=cfg.im_flow_matching.training.batch_size if batch_size is None else batch_size,
                                                    shuffle=False,
                                                    prefetch_factor=prefetch_factor,
                                                    persistent_workers=persistent_workers,
                                                    collate_fn=padded_pc_collate_fn,
                                                    pin_memory=True)
    return test_half_baseline_dataloader


##################################################################
# Some utility classes for computing the metrics
##################################################################

class ReconstructionMetricMiniMediator(ReconstructionMetricMediator):
    def __init__(self, cfg, dataset, dataset_name, force_reinitialize=False):
        # We shall not call the __init__ of the parent class as we do not want its initialized values.
        self.cfg = cfg
        self.dataset = dataset
        self.dataset_name = dataset_name
        self.df_path = self.distance_field_path()
        self.occupancy_threshold = self.cfg.im_configs.training.occupancy_radius
        assert self.occupancy_threshold == 0.016, "Do you want to use a different radius from 0.016???"
        print(f"Occupancy threshold set to {self.occupancy_threshold}")
        # We build the distance field if it does not exist or if we are explicitly asked to
        required_sample_names = [dataset[x]["filename"] for x in range(len(dataset))]
        if force_reinitialize or not os.path.exists(self.df_path) or any(
                not os.path.exists(os.path.join(self.df_path, name)) for name in required_sample_names):
            print("Distance field does not exist or explicitly asked to regenerate")
            # Some debugging info
            print(
                f"{force_reinitialize=}, Samples not existent {not os.path.exists(self.df_path)}, Missing samples: {any(not os.path.exists(os.path.join(self.df_path, name)) for name in required_sample_names)}")
            self._build_ground_truth_field()

    # We need not change much apart from the distance field location
    def distance_field_path(self) -> str:
        if self.dataset_name in ["atm", "topcow", "costa"]:
            return os.path.join(PROJECT_ROOT_DIR, "ood_checks", self.dataset_name, "rendering")
        else:
            return "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/renderings"


##################################################################
# The inference code
##################################################################

@torch.inference_mode()
def inference(dataset_name):
    # Seed everything to ensure nearly reproducible results
    set_reproducible_seed(42)
    cfg.im_configs.training.chunk_size = 128
    print(f"Using a {cfg.im_configs.training.num_points_per_axis_sampling} grid for inference.")
    model = create_im_model(cfg)
    print("Using test split for inference.")
    test_half_loader = create_downstream_dataloaders(batch_size=1, cfg=cfg, dataset_name=dataset_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print("Choosing model checkpoints from COSTA and Combined")
    # dataset_type = "combined" if dataset_name in ["atm", "topcow", "kidney"] else "costa"
    dataset_type = "combined"
    cfg.im_configs.dataset.dataset_type = dataset_type
    print(f"Loading model checkpoints type from: {cfg.im_configs.dataset.dataset_type}")
    load_im_model_and_optimizer(cfg=cfg,
                                model=model,
                                name="last.pth", #"best_model.pth",
                                optimizer=None)
    model.to(device)
    model.eval()
    if dataset_name == "kidney":
        print("Using kidney-specific settings for inference.")
        print("Creating crops of size 150 for kidney.")
        cfg.im_configs.training.num_points_per_axis_sampling = 150
    num_points_per_axis, chunk_size = cfg.im_configs.training.num_points_per_axis_sampling, cfg.im_configs.training.chunk_size  # 256, 64
    # We define the save directory for predictions

    pred_dir = get_prediction_dir(dataset_name=dataset_name)
    os.makedirs(pred_dir, exist_ok=True)
    # The changes end here
    test_metric_mediator = ReconstructionMetricMiniMediator(cfg=cfg,
                                                            dataset=test_half_loader.dataset,
                                                            dataset_name=dataset_name,
                                                            force_reinitialize=False)
    print(f"Running inference on {len(test_half_loader.dataset)} samples.")
    
    run_chunked_prediction(
        chunk_size=chunk_size,
        device=device,
        model=model,
        num_points_per_axis=num_points_per_axis,
        resolution_tuple=None,
        save_dir=pred_dir,
        dataloader=test_half_loader,
    )

    # We can also compute the metrics
    metric_dict = test_metric_mediator.compute_metrics(prediction_dir=pred_dir)
    print("Test metrics:")
    for k, v in metric_dict.items():
        print(f"{k}: {v}")


# Now, the same operation for the baseline model
@torch.inference_mode()
def baseline_inference(dataset_name):
    # Seed everything to ensure nearly reproducible results
    set_reproducible_seed(42)
    cfg.im_configs.training.model_name = "shape2vec"
    cfg.im_configs.training.is_baseline = False
    cfg.im_configs.training.chunk_size = 128
    print(f"Using a {cfg.im_configs.training.num_points_per_axis_sampling} grid for inference.")
    model = create_im_model(cfg)
    print("Using test split for inference.")
    test_baseline_half_loader = create_baseline_downstream_dataloaders(batch_size=1, cfg=cfg, dataset_name=dataset_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.im_configs.dataset.dataset_type = "combined"
    print(f"Loading model checkpoints type from: {cfg.im_configs.dataset.dataset_type}")
    load_im_model_and_optimizer(cfg=cfg,
                                model=model,
                                name="last.pth",
                                optimizer=None)
    model.to(device)
    model.eval()
    if dataset_name == "kidney":
        print("Using kidney-specific settings for inference.")
        print("Creating crops of size 150 for kidney.")
        cfg.im_configs.training.num_points_per_axis_sampling = 150
    num_points_per_axis, chunk_size = cfg.im_configs.training.num_points_per_axis_sampling, cfg.im_configs.training.chunk_size  # 256, 64
    # We define the save directory for predictions

    pred_dir = get_baseline_prediction_dir(dataset_name=dataset_name)
    # We make another subfolder to indicate which baseline method we are actually using
    pred_dir = os.path.join(pred_dir, "shape2vec_baseline")
    os.makedirs(pred_dir, exist_ok=True)
    # The changes end here
    test_metric_mediator = ReconstructionMetricMiniMediator(cfg=cfg,
                                                            dataset=test_baseline_half_loader.dataset,
                                                            dataset_name=dataset_name,
                                                            force_reinitialize=False)
    print(f"Running inference on {len(test_baseline_half_loader.dataset)} samples.")

    run_chunked_prediction(
        chunk_size=chunk_size,
        device=device,
        model=model,
        num_points_per_axis=num_points_per_axis,
        resolution_tuple=None,
        save_dir=pred_dir,
        dataloader=test_baseline_half_loader,
    )
    # We can also compute the metrics
    metric_dict = test_metric_mediator.compute_metrics(prediction_dir=pred_dir)
    print("Test metrics:")
    for k, v in metric_dict.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    baseline_inference(dataset_name="kidney")  # Options: "atm", "topcow", "costa","kidney"
    # inference(dataset_name="kidney")  # Options: "atm", "topcow", "costa","kidney"