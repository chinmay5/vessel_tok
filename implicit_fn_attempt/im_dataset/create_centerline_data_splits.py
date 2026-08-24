import glob
import os
import random
from typing import List

from environment_setup import PROJECT_ROOT_DIR, load_config
from utils.dataset_utils import dataset_dict
from utils.file_utils import save_pickle


def no_overlap(train_files: List, val_files: List, test_files: List) -> bool:
    train_set = set(train_files)
    val_set = set(val_files)
    test_set = set(test_files)
    return train_set.isdisjoint(val_set) and train_set.isdisjoint(test_set) and val_set.isdisjoint(test_set)


def train_val_test_split(dataset_centerlines: List, dataset_iden: str):
    random.seed(42)
    random.shuffle(dataset_centerlines)
    train_len, val_len = int(0.75 * len(dataset_centerlines)), int(0.1 * len(dataset_centerlines))
    train_files = dataset_centerlines[:train_len]
    val_files = dataset_centerlines[train_len: train_len + val_len]
    test_files = dataset_centerlines[train_len + val_len:]
    print(f'Train, Val, Test sizes: {len(train_files)}, {len(val_files)}, {len(test_files)}')
    print("\n".join(test_files))
    assert no_overlap(train_files, val_files, test_files)
    save_pickle(train_files, os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets", f"train_{dataset_iden}_files.pkl"))
    save_pickle(val_files, os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets", f"val_{dataset_iden}_files.pkl"))
    save_pickle(test_files, os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets", f"test_{dataset_iden}_files.pkl"))
    save_pickle(dataset_centerlines, os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets", f"all_{dataset_iden}_files.pkl"))


if __name__ == "__main__":
    cfg = load_config()
    print(f"Using path {cfg.setup.ALL_CENTERLINES_PATH} for creating the datasets")
    all_cnt_files = glob.glob(load_config().setup.ALL_CENTERLINES_PATH + "/*.vtp")
    for dataset_string, dataset_iden in dataset_dict.items():
        print(f"\nProcessing dataset: {dataset_string} \n")
        dataset_centerline = [f for f in all_cnt_files if dataset_string in f]
        train_val_test_split(dataset_centerline, dataset_iden)
    # We also create a combined dataset with all the centerlines
    print(f"\nProcessing combined dataset: all \n")
    train_val_test_split(all_cnt_files, "combined")