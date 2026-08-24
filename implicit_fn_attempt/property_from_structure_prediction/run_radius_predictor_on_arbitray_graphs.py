import glob
import os
import numpy as np
import pyvista as pv
import torch

from tqdm import tqdm

from environment_setup import load_config, category_id_to_name, get_dataset_name_from_category
from implicit_fn_attempt.property_from_structure_prediction.train_radius_predictor import \
    load_regression_model_and_optimizer, save_as_vtp, TransformerEdgeRegressor


########################################
# Important utility functions.
def load_scaled_vtp_with_edges(graph_filename) -> (np.ndarray, torch.Tensor, torch.Tensor):
    """
    Loads the cow dataset as a file and returns the pytorch geometric graph object
    :param graph_filename: Absolute path of the file to load
    :return: pyG graph file
    """
    graph_data = pv.read(graph_filename)
    xmin, xmax, ymin, ymax, zmin, zmax = graph_data.bounds
    # 2) Compute center of the bounding box
    center = np.array([
        (xmax + xmin) / 2.0,
        (ymax + ymin) / 2.0,
        (zmax + zmin) / 2.0
    ], dtype=float)

    # 3) Translate so center → origin
    graph_data.points -= center

    # 4) Compute half‐extents, then pick the largest one for isotropic scale
    half_extents = np.array([
        (xmax - xmin) / 2.0,
        (ymax - ymin) / 2.0,
        (zmax - zmin) / 2.0
    ], dtype=float)
    scale = half_extents.max()
    graph_data.points /= scale  # now all coords ∈ [−1,1], aspect ratio preserved

    edge_index = torch.tensor(np.asarray(graph_data.lines.reshape(-1, 3)), dtype=torch.int64)[:, 1:]  # [E, 2]
    return torch.as_tensor(graph_data.points, dtype=torch.float32), edge_index

@torch.inference_mode()
def predict_radius_and_save_graph(
        dataset_category: str,
        graph_dir: str,
        best_ckpt_path: str,
        device: torch.device,
        save_predictions_dir: str,
):

    model = TransformerEdgeRegressor(
        dim=384,
        number_of_heads=6,
        dim_head=64,
        depth=4,
        mlp_ratio=4.0,
        dropout=0.0,
    )
    map_loc = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, best_val_loss = load_regression_model_and_optimizer(
        model=model,
        name=best_ckpt_path,
        optimizer=None,
        scheduler=None,
        map_location=map_loc,
    )

    model.to(device)
    model.eval()

    os.makedirs(save_predictions_dir, exist_ok=True)

    prediction_samples = glob.glob(os.path.join(graph_dir, "*.vtp"))
    # We run inference only on the samples that are matching the dataset category.
    # We use the radius dataset for this filtering.
    dataset_names = get_dataset_name_from_category(cat_name=dataset_category)
    # NOTE: For pulmonaryAV, we need to have a patch here.
    # If we run the model again, we should fix this patch.
    # TODO: The typo should be fixed in the environment_setup.py
    if dataset_names[0] == "pulmonayAV":
        dataset_names[0] = "pulmonary_AV".lower()
    prediction_samples = [sample for sample in prediction_samples if any(dataset_name in sample.lower() for dataset_name in dataset_names)]
    print(f"Found {len(prediction_samples)} samples for category {dataset_category} in {graph_dir} after filtering with dataset names {dataset_names}.")
    pbar = tqdm(range(len(prediction_samples)), desc="Radius prediction inference", dynamic_ncols=False)
    with torch.no_grad():
        for idx in pbar:
            graph_filename = prediction_samples[idx]
            points, edge_index = load_scaled_vtp_with_edges(graph_filename=graph_filename)
            # Putting tensors on the GPU
            points = points.to(device)
            edge_index = edge_index.to(device)
            pred = model(points.unsqueeze(0),
                         torch.zeros(1, points.shape[0], dtype=torch.bool).to(device),
                         edge_index.unsqueeze(0)
                    ).float()

            edge_index_2E = edge_index.t().contiguous().cpu().numpy()  # [2,E]
            pred_path = os.path.join(save_predictions_dir, os.path.basename(graph_filename))
            save_as_vtp(nodes=points.cpu(),
                        edge_index=edge_index_2E,
                        edge_attr=pred.float().squeeze(0).detach().cpu().numpy(),
                        save_path=pred_path)


if __name__ == "__main__":
    cfg = load_config()
    # Run the prediction on the reconstruction graphs and save the graphs with predicted radius.
    for dataset_category in category_id_to_name.values(): # [airway, costa, pas, pulmonaryAV]
        predict_radius_and_save_graph(
            dataset_category = dataset_category,
            graph_dir="/mnt/dog/chinmay/temp/res_256_samples/ours_reconstruction_graphs/recons",
            best_ckpt_path=os.path.join(cfg.radius_pred_configs.training.ckpt_loc, f"best_model_{dataset_category}.pth"),
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            save_predictions_dir="/mnt/dog/chinmay/temp/attributed_graph_inference/ours_reconstruction_graphs/recons_with_rad"
        )
        # We also run the inference on the samples generated using the diffusion model.
        predict_radius_and_save_graph(
            dataset_category=dataset_category,
            graph_dir="/mnt/dog/chinmay/temp/skeleton_ablation_graphs/ours",
            best_ckpt_path=os.path.join(cfg.radius_pred_configs.training.ckpt_loc,
                                        f"best_model_{dataset_category}.pth"),
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            save_predictions_dir="/mnt/dog/chinmay/temp/attributed_graph_inference/ours_reconstruction_graphs/gen_with_rad"
        )