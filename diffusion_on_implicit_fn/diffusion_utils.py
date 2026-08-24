import os
from collections import defaultdict

import torch

from utils.file_utils import load_pickle, save_pickle


def get_diffusion_checkpoint_dir(cfg, im_ckpt_dir) -> str:
    ckpt_loc = cfg.im_diff_configs.training.ckpt_loc
    os.makedirs(ckpt_loc, exist_ok=True)
    model_name = cfg.im_diff_configs.model.model_type
    save_dir = os.path.join(ckpt_loc, model_name, im_ckpt_dir)
    return save_dir


def get_generated_point_cloud_dir(cfg, im_pc_dir:str) -> str:
    """
    Returns the directory where the generated point cloud data is saved.
    :param cfg: Configuration object
    :return: Directory path as a string
    """
    pc_save_dir = cfg.im_diff_configs.training.result_save_dir
    os.makedirs(pc_save_dir, exist_ok=True)
    model_name = cfg.im_diff_configs.model.model_type
    # Reusing the structure from the implicit function model
    # This way, we are more consistent with our folder structure, avoiding unwanted bugs
    save_dir = os.path.join(pc_save_dir, model_name, im_pc_dir)
    return save_dir


# Code taken from https://github.com/cvignac/MiDi/blob/master/midi/diffusion/distributions.py
class DistributionNodes:
    def __init__(self, cfg, dataloader):
        """ Compute the distribution of the number of nodes in the dataset, and sample from this distribution.
            count_dict: dict. The keys are num_nodes, the values are counts
        """
        count_dict = self.get_count_dict(cfg=cfg, dataloader=dataloader)
        max_n_nodes = max(count_dict.keys())
        prob = torch.zeros(max_n_nodes + 1)
        for num_nodes, count in count_dict.items():
            prob[num_nodes] = count

        self.prob = prob / prob.sum()
        self.m = torch.distributions.Categorical(prob)

    def sample_n(self, n_samples, device):
        idx = self.m.sample((n_samples,))
        return idx.to(device)

    def log_prob(self, batch_n_nodes):
        assert len(batch_n_nodes.size()) == 1
        probas = self.prob[batch_n_nodes.to(self.prob.device)]
        log_p = torch.log(probas + 1e-10)
        return log_p.to(batch_n_nodes.device)

    @staticmethod
    def build_count_dict(dataloader) -> defaultdict:
        count_dict = defaultdict(int)
        for data_dict in dataloader:
            n_nodes = (~data_dict["sampled_pc_mask"]).sum(axis=1).tolist()
            for x in n_nodes:
                count_dict[x] += 1
        return count_dict

    def get_count_dict(self, cfg, dataloader):
        dataset_name = cfg.im_configs.dataset.dataset_type
        count_pkl_dir = cfg.im_diff_configs.training.count_dict_loc
        count_pkl_name = os.path.join(count_pkl_dir, f"{dataset_name}_count_dict.pkl")
        if os.path.exists(count_pkl_name):
            print(f"Loading count dict from {count_pkl_name}")
            return load_pickle(filename=count_pkl_name)
        # We need to generate the count dict
        print(f"Count dict not found at {count_pkl_name}. Generating it from the dataloader.")
        count_dict = self.build_count_dict(dataloader=dataloader)
        os.makedirs(count_pkl_dir, exist_ok=True)
        save_pickle(arr=count_dict, filename=count_pkl_name)
        print(f"Saved count dict to {count_pkl_name}")
        return count_dict
