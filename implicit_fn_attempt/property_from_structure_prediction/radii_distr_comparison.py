import os
import glob
import csv
import numpy as np
import torch
import pyvista as pv
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp, wasserstein_distance
from scipy.spatial.distance import jensenshannon

from environment_setup import (
    load_config,
    category_id_to_name,
    get_dataset_name_from_category,
    PROJECT_ROOT_DIR,
)
from implicit_fn_attempt.property_from_structure_prediction.train_radius_predictor import (
    load_scaled_vtp_with_edge_information,
)
from utils.file_utils import load_pickle


# ---------------------------------------------------------------------
# Loading utilities
# ---------------------------------------------------------------------

def get_category_dataset_names(dataset_category):
    names = get_dataset_name_from_category(cat_name=dataset_category)

    fixed = []
    for name in names:
        lname = name.lower()
        if lname == "pulmonayav":
            fixed.append("pulmonary")
            fixed.append("pulmonary_av")
        else:
            fixed.append(lname)

    return fixed


def filename_matches_category(filename, dataset_category):
    fname = os.path.basename(filename).lower()
    names = get_category_dataset_names(dataset_category)
    return any(name in fname for name in names)


def load_gt_train_radii(cfg, dataset_category, split="train"):
    base_location = os.path.join(
        PROJECT_ROOT_DIR,
        "implicit_fn_attempt",
        "im_dataset",
        "individual_datasets",
    )

    split_file = os.path.join(base_location, f"{split}_combined_files.pkl")
    files = load_pickle(split_file)

    files = [
        f for f in files
        if filename_matches_category(f, dataset_category)
    ]

    all_radii = []

    for f in files:
        filename = os.path.basename(f)
        graph_path = os.path.join(cfg.setup.ALL_CENTERLINES_PATH, filename)

        _, _, edge_attr = load_scaled_vtp_with_edge_information(graph_path)

        if torch.is_tensor(edge_attr):
            edge_attr = edge_attr.detach().cpu().numpy()

        edge_attr = np.asarray(edge_attr).reshape(-1)
        edge_attr = edge_attr[np.isfinite(edge_attr)]
        edge_attr = edge_attr[edge_attr > 0]  # filter out non-positive or near-zero radii

        all_radii.append(edge_attr)

    if len(all_radii) == 0:
        raise ValueError(
            f"No ground-truth radii found for category {dataset_category} in split {split}."
        )

    return np.concatenate(all_radii)


def load_predicted_radii_from_vtp(vtp_file):
    _, _, edge_attr = load_scaled_vtp_with_edge_information(graph_filename=vtp_file)
    if torch.is_tensor(edge_attr):
        edge_attr = edge_attr.detach().cpu().numpy()
    return edge_attr


def load_combined_predicted_radii(prediction_dirs, dataset_category):
    all_files = []

    for folder in prediction_dirs:
        files = glob.glob(os.path.join(folder, "*.vtp"))
        files = [
            f for f in files
            if filename_matches_category(f, dataset_category)
        ]
        all_files.extend(files)

    all_radii = []

    for f in all_files:
        radii = load_predicted_radii_from_vtp(f)
        radii = np.asarray(radii).reshape(-1)
        radii = radii[np.isfinite(radii)]
        radii = radii[radii > 0]
        all_radii.append(radii)

    if len(all_radii) == 0:
        return np.array([]), all_files

    return np.concatenate(all_radii), all_files


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

def histogram_probabilities(x, y, bins=100):
    combined = np.concatenate([x, y])
    bin_edges = np.histogram_bin_edges(combined, bins=bins)

    px, _ = np.histogram(x, bins=bin_edges, density=False)
    py, _ = np.histogram(y, bins=bin_edges, density=False)

    px = px.astype(np.float64)
    py = py.astype(np.float64)

    px = px / max(px.sum(), 1.0)
    py = py / max(py.sum(), 1.0)

    eps = 1e-12
    px = px + eps
    py = py + eps

    px = px / px.sum()
    py = py / py.sum()

    return px, py, bin_edges


def compute_distribution_metrics(gt, pred, bins=100):
    gt = np.asarray(gt).reshape(-1)
    pred = np.asarray(pred).reshape(-1)

    gt = gt[np.isfinite(gt)]
    pred = pred[np.isfinite(pred)]

    px, py, _ = histogram_probabilities(gt, pred, bins=bins)

    ks = ks_2samp(gt, pred)
    js = jensenshannon(px, py, base=2.0)

    quantiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    gt_q = np.quantile(gt, quantiles)
    pred_q = np.quantile(pred, quantiles)

    metrics = {
        "n_gt_edges": len(gt),
        "n_pred_edges": len(pred),

        "gt_mean": float(np.mean(gt)),
        "pred_mean": float(np.mean(pred)),
        "mean_abs_error": float(abs(np.mean(gt) - np.mean(pred))),

        "gt_std": float(np.std(gt)),
        "pred_std": float(np.std(pred)),
        "std_abs_error": float(abs(np.std(gt) - np.std(pred))),

        "gt_median": float(np.median(gt)),
        "pred_median": float(np.median(pred)),
        "median_abs_error": float(abs(np.median(gt) - np.median(pred))),

        "wasserstein_distance": float(wasserstein_distance(gt, pred)),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),

        "jensen_shannon_distance": float(js),
        "histogram_overlap": float(np.minimum(px, py).sum()),

        "mean_abs_quantile_error": float(np.mean(np.abs(gt_q - pred_q))),
        "max_abs_quantile_error": float(np.max(np.abs(gt_q - pred_q))),
    }

    for q, gq, pq in zip(quantiles, gt_q, pred_q):
        qname = int(q * 100)
        metrics[f"gt_q{qname}"] = float(gq)
        metrics[f"pred_q{qname}"] = float(pq)
        metrics[f"abs_q{qname}_error"] = float(abs(gq - pq))

    return metrics


# ---------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------

def finite_positive(x):
    x = np.asarray(x).reshape(-1)
    x = x[np.isfinite(x)]
    x = x[x > 0]
    return x


def robust_bin_edges(
    gt,
    pred,
    bins=50,
    lower_percentile=0.0,
    upper_percentile=99.5,
):
    """
    Builds plotting bins using robust percentile limits.

    This avoids one large outlier forcing almost all values into the first bin.
    Metrics are still computed on the full data.
    """
    combined = np.concatenate([gt, pred])
    combined = finite_positive(combined)

    lo = float(np.percentile(combined, lower_percentile))
    hi = float(np.percentile(combined, upper_percentile))

    if hi <= lo:
        hi = lo + 1e-6

    return np.linspace(lo, hi, bins + 1), lo, hi


def print_distribution_diagnostics(category, gt, pred):
    combined = np.concatenate([gt, pred])

    print(f"\n[{category}] radius diagnostics")
    print(f"  GT:   min={gt.min():.6g}, p50={np.percentile(gt, 50):.6g}, "
          f"p95={np.percentile(gt, 95):.6g}, p99={np.percentile(gt, 99):.6g}, "
          f"p99.5={np.percentile(gt, 99.5):.6g}, max={gt.max():.6g}")
    print(f"  Pred: min={pred.min():.6g}, p50={np.percentile(pred, 50):.6g}, "
          f"p95={np.percentile(pred, 95):.6g}, p99={np.percentile(pred, 99):.6g}, "
          f"p99.5={np.percentile(pred, 99.5):.6g}, max={pred.max():.6g}")
    print(f"  Combined max / p99.5 = {combined.max() / max(np.percentile(combined, 99.5), 1e-12):.3f}")


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_combined_distribution_comparison(
    results,
    save_dir,
    bins=50,
    log_y=False,
    robust_plot_upper_percentile=99.5,
):
    os.makedirs(save_dir, exist_ok=True)

    categories = [r["category"] for r in results]
    num_categories = len(categories)
    rows = (num_categories + 1) // 2

    # ---------------------------------------------------------------
    # Histogram plot with robust binning
    # ---------------------------------------------------------------
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(12, 5 * rows),
        sharey=False,  # important: do not force same y-axis across categories
    )
    axes = np.asarray(axes).reshape(-1)

    for i, r in enumerate(results):
        gt = finite_positive(r["gt"])
        pred = finite_positive(r["pred"])

        print_distribution_diagnostics(categories[i], gt, pred)

        bin_edges, lo, hi = robust_bin_edges(
            gt,
            pred,
            bins=bins,
            lower_percentile=0.0,
            upper_percentile=robust_plot_upper_percentile,
        )

        gt_plot = gt[(gt >= lo) & (gt <= hi)]
        pred_plot = pred[(pred >= lo) & (pred <= hi)]

        frac_gt_hidden = 1.0 - (len(gt_plot) / max(len(gt), 1))
        frac_pred_hidden = 1.0 - (len(pred_plot) / max(len(pred), 1))

        axes[i].hist(
            gt_plot,
            bins=bin_edges,
            density=True,
            alpha=0.5,
            label="Ground truth train",
        )
        axes[i].hist(
            pred_plot,
            bins=bin_edges,
            density=True,
            alpha=0.5,
            label="Predicted combined",
        )

        axes[i].set_xlabel("Radius")
        axes[i].set_ylabel("Density")
        axes[i].set_title(
            f"{categories[i]}\n"
            f"xlim p0-p{robust_plot_upper_percentile}; "
            f"hidden GT={frac_gt_hidden:.2%}, Pred={frac_pred_hidden:.2%}"
        )

        if log_y:
            axes[i].set_yscale("log")

        axes[i].legend()

    for j in range(len(results), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "combined_histograms_robust.png"), dpi=200)
    plt.close()

    # ---------------------------------------------------------------
    # Full-range histogram plot for debugging outliers
    # ---------------------------------------------------------------
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(12, 5 * rows),
        sharey=False,
    )
    axes = np.asarray(axes).reshape(-1)

    for i, r in enumerate(results):
        gt = finite_positive(r["gt"])
        pred = finite_positive(r["pred"])

        combined = np.concatenate([gt, pred])
        bin_edges = np.linspace(combined.min(), combined.max(), bins + 1)

        axes[i].hist(gt, bins=bin_edges, density=True, alpha=0.5, label="Ground truth train")
        axes[i].hist(pred, bins=bin_edges, density=True, alpha=0.5, label="Predicted combined")

        axes[i].set_xlabel("Radius")
        axes[i].set_ylabel("Density")
        axes[i].set_title(f"{categories[i]} full range")
        axes[i].legend()

    for j in range(len(results), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "combined_histograms_full_range_debug.png"), dpi=200)
    plt.close()

    # ---------------------------------------------------------------
    # CDF plot
    # ---------------------------------------------------------------
    fig, axes = plt.subplots(rows, 2, figsize=(12, 5 * rows), sharey=True)
    axes = np.asarray(axes).reshape(-1)

    for i, r in enumerate(results):
        gt = np.sort(finite_positive(r["gt"]))
        pred = np.sort(finite_positive(r["pred"]))

        gt_cdf = np.arange(1, len(gt) + 1) / len(gt)
        pred_cdf = np.arange(1, len(pred) + 1) / len(pred)

        axes[i].plot(gt, gt_cdf, label="Ground truth train")
        axes[i].plot(pred, pred_cdf, label="Predicted combined")
        axes[i].set_xlabel("Radius")
        axes[i].set_title(categories[i])

        if i % 2 == 0:
            axes[i].set_ylabel("CDF")

        axes[i].legend()

    for j in range(len(results), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "combined_cdfs.png"), dpi=200)
    plt.close()

    # ---------------------------------------------------------------
    # Q-Q plot
    # ---------------------------------------------------------------
    fig, axes = plt.subplots(rows, 2, figsize=(12, 6 * rows), sharey=False, sharex=False)
    axes = np.asarray(axes).reshape(-1)

    for i, r in enumerate(results):
        gt = finite_positive(r["gt"])
        pred = finite_positive(r["pred"])

        qs = np.linspace(0.01, 0.99, 99)
        gt_q = np.quantile(gt, qs)
        pred_q = np.quantile(pred, qs)

        lo = min(gt_q.min(), pred_q.min())
        hi = max(gt_q.max(), pred_q.max())

        buffer = 0.05 * (hi - lo)
        lo -= buffer
        hi += buffer

        axes[i].scatter(gt_q, pred_q, s=12)
        axes[i].plot([lo, hi], [lo, hi], linestyle="--", label="Perfect match")
        axes[i].set_xlim(lo, hi)
        axes[i].set_ylim(lo, hi)
        axes[i].set_xlabel("Ground truth quantiles")
        axes[i].set_title(categories[i])

        if i % 2 == 0:
            axes[i].set_ylabel("Predicted quantiles")

        axes[i].legend()

    for j in range(len(results), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "combined_qq_plots.png"), dpi=200)
    plt.close()


# ---------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------

def evaluate_radius_predictions(
    prediction_dirs,
    output_dir,
    split="train",
    bins=50,
    make_plots=True,
    robust_plot_upper_percentile=99.5,
):
    cfg = load_config()
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    combined_results = []

    for dataset_category in category_id_to_name.values():
        print(f"\nEvaluating category: {dataset_category}")

        gt = load_gt_train_radii(
            cfg=cfg,
            dataset_category=dataset_category,
            split=split,
        )

        pred, pred_files = load_combined_predicted_radii(
            prediction_dirs=prediction_dirs,
            dataset_category=dataset_category,
        )

        print(f"GT edges: {len(gt)}")
        print(f"Pred edges: {len(pred)}")
        print(f"Prediction files: {len(pred_files)}")

        if len(gt) == 0 or len(pred) == 0:
            print(f"[Skipping] Empty GT or prediction distribution for {dataset_category}")
            continue

        metrics = compute_distribution_metrics(gt, pred, bins=bins)
        metrics["category"] = dataset_category
        metrics["num_prediction_files"] = len(pred_files)

        all_results.append(metrics)
        combined_results.append({
            "category": dataset_category,
            "gt": gt,
            "pred": pred,
        })

    csv_path = os.path.join(output_dir, "radius_distribution_metrics.csv")

    if len(all_results) > 0:
        fieldnames = list(all_results[0].keys())

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

        print(f"\nSaved metrics to: {csv_path}")

    if make_plots and len(combined_results) > 0:
        plot_combined_distribution_comparison(
            results=combined_results,
            save_dir=output_dir,
            bins=bins,
            robust_plot_upper_percentile=robust_plot_upper_percentile,
        )

    return all_results


if __name__ == "__main__":
    # Compare how the reconstruction from the VAE and the generated samples from the diffusion model match the ground-truth radius distribution.
    prediction_dirs = [
        "/mnt/dog/chinmay/temp/attributed_graph_inference/ours_reconstruction_graphs/recons_with_rad",
        "/mnt/dog/chinmay/temp/attributed_graph_inference/ours_reconstruction_graphs/gen_with_rad",
    ]

    output_dir = "/mnt/dog/chinmay/temp/attributed_graph_inference/radius_distribution_eval"

    results = evaluate_radius_predictions(
        prediction_dirs=prediction_dirs,
        output_dir=output_dir,
        split="train",
        bins=10,  # changed from 10 to 50 for better visual resolution
        make_plots=True,
        robust_plot_upper_percentile=99.5,
    )

    for r in results:
        print("\n", r["category"])
        print("  Wasserstein:", r["wasserstein_distance"])
        print("  KS statistic:", r["ks_statistic"])
        print("  JS distance:", r["jensen_shannon_distance"])
        print("  Histogram overlap:", r["histogram_overlap"])
        print("  Mean abs quantile error:", r["mean_abs_quantile_error"])