from typing import Tuple

from torch.utils.data import DataLoader

from implicit_fn_attempt.im_dataset.individual_datasets.COSTADataset import create_costa_dataloaders
from implicit_fn_attempt.im_dataset.individual_datasets.aeropath_with_atm_dataset import create_aero_path_dataloaders
from implicit_fn_attempt.im_dataset.individual_datasets.aggregated_centerlines_im_dataset import \
    create_pulmonary_dataloaders, create_hipas_dataloaders
from implicit_fn_attempt.im_dataset.individual_datasets.aiib_dataset import create_aiib_dataloaders
from implicit_fn_attempt.im_dataset.individual_datasets.atm_dataset import create_atm_dataloaders
from implicit_fn_attempt.im_dataset.individual_datasets.combined_centerlines_dataset import \
    create_combined_centerlines_dataloaders
from implicit_fn_attempt.im_dataset.individual_datasets.expanded_dataset import create_expanded_dataloaders


def create_dataloaders(cfg, batch_size=None, is_diffusion_dataset=False, is_eval=False) -> Tuple[
    DataLoader, DataLoader, DataLoader, DataLoader]:
    # We return the dataloader based on the kind of dataset from the configuration
    dataset_type = cfg.im_configs.dataset.dataset_type
    # A special case where we might want to swap the inference dataset.
    if is_eval and cfg.im_configs.dataset.test_dataset is not None:
        print("Switching to a different test dataset: ", cfg.im_configs.dataset.test_dataset)
        dataset_type = cfg.im_configs.dataset.test_dataset
    assert dataset_type in ['atm', 'pulmonary', 'hipas', 'aiib', 'aero', 'expand',
                            'costa', 'combined'], f"Unknown dataset type {dataset_type}"
    print(f"Creating dataloaders for dataset type: {dataset_type}")
    if dataset_type == "aiib":
        return create_aiib_dataloaders(cfg=cfg,
                                       batch_size=batch_size,
                                       is_diffusion_dataset=is_diffusion_dataset)
    elif dataset_type == "aero":
        return create_aero_path_dataloaders(cfg=cfg,
                                            batch_size=batch_size,
                                            is_diffusion_dataset=is_diffusion_dataset)
    elif dataset_type == "atm":
        return create_atm_dataloaders(cfg=cfg,
                                      batch_size=batch_size,
                                      is_diffusion_dataset=is_diffusion_dataset)
    elif dataset_type == "expand":
        return create_expanded_dataloaders(cfg=cfg,
                                           batch_size=batch_size,
                                           is_diffusion_dataset=is_diffusion_dataset)

    elif dataset_type == "pulmonary":
        return create_pulmonary_dataloaders(cfg=cfg,
                                            batch_size=batch_size,
                                            is_diffusion_dataset=is_diffusion_dataset)
    elif dataset_type == "hipas":
        return create_hipas_dataloaders(cfg=cfg,
                                        batch_size=batch_size,
                                        is_diffusion_dataset=is_diffusion_dataset)
    elif dataset_type == "costa":
        return create_costa_dataloaders(cfg=cfg,
                                        batch_size=batch_size,
                                        is_diffusion_dataset=is_diffusion_dataset)
    elif dataset_type == "combined":
        return create_combined_centerlines_dataloaders(cfg=cfg,
                                                       batch_size=batch_size,
                                                       is_diffusion_dataset=is_diffusion_dataset)
    else:
        raise NotImplementedError(f"Dataset type {dataset_type} not implemented")
