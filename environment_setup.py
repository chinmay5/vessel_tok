import os
import time

import numpy as np
import torch
from omegaconf import OmegaConf
import sys

PROJECT_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_config():
    """
    Loads the configuration from a YAML file using OmegaConf.

    Args:
        config_file (str): Path to the YAML configuration file.

    Returns:
        OmegaConf object: The loaded configuration.
    """
    if os.getenv("SLURM_JOB_USER") is not None:
        config_file = os.path.join(PROJECT_ROOT_DIR, "configs", "base_config_cluster.yaml")
    else:
        config_file = os.path.join(PROJECT_ROOT_DIR, "configs", "base_config.yaml")
    print(f"Loading config from {config_file}")
    cfg = OmegaConf.load(config_file)
    # Enabling override from the command line
    cli_conf = OmegaConf.from_cli(sys.argv[1:])
    #Merge them (cli_conf wins)
    cfg = OmegaConf.merge(cfg, cli_conf)
    return cfg


# Let us define the special tokens for the transformer model
START_TOKEN = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32).unsqueeze(0)
END_TOKEN = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32).unsqueeze(0)
SOFT_RESTART = np.ones((5, 3)) * -100 # This is a special token to indicate a soft restart in the sequence


def time_logging(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        print(f"{func.__name__} took {execution_time:.4f} seconds, {execution_time/60:.4f} minutes to execute.")
        return result
    return wrapper

# Specific mapping of categories to numbers
def get_label_from_cateogory_name(label):
    if label.lower() in ["atm", "aeropath", "aiib"]:
        return 0
    elif label.lower() in ["costa"]:
        return 1
    elif label.lower() in ["hipas", "parse"]:
        return 2
    elif label.lower() in ["pulmonary"]:
        return 3
    raise ValueError(f"Unknown label name {label} provided.")

category_id_to_name = {
    0: "airway",
    1: "costa",
    2: "pas",
    3: "pulmonayAV",
}

# TODO: Fix this later
PAD_TOKEN = 0  # The token used for padding point_cloud values. PC lies in [-1, 1]


def get_dataset_name_from_category(cat_name):
    assert cat_name in category_id_to_name.values(), "Invalid category name provided."
    if cat_name == "airway":
        return ["atm", "aeropath", "aiib"]
    elif cat_name == "costa":
        return ["costa"]
    elif cat_name == "pas":
        return ["hipas", "parse"]
    else:
        return ["pulmonayAV"] 
