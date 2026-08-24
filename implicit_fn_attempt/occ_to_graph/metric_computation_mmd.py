import os
import glob
import csv
from typing import Dict, List, Tuple, Optional

import numpy as np
import nibabel as nib
from scipy import ndimage
from skimage.measure import euler_number

from tqdm import tqdm


# ============================================================
# EDIT THIS SECTION ONLY
# ============================================================

OUT_CSV = "/mnt/dog/chinmay/temp/check_betti_volume_mmd_cov_results.csv"

EXPERIMENTS = [
    # {
    #     "setting": "conditional",
    #     "method": "shape2vec",
    #     "real_folder": "/home/chinmayp/workspace/vessel_mae/implicit_fn_attempt/im_training/gt_distance_fields/occupancy/resolution_512",
    #     "generated_folder": "/home/chinmayp/workspace/vessel_mae/diffusion_on_implicit_fn/pc_samples/kl_d256_m512_l4_d24_edm/occupancy/kl_d256_m512_l4_shape2vec/combined/baseline/epoch_inference",
    # },
    # {
    #     "setting": "conditional",
    #     "method": "hunyuan",
    #     "real_folder": "/home/chinmayp/workspace/vessel_mae/implicit_fn_attempt/im_training/gt_distance_fields/occupancy/resolution_512",
    #     "generated_folder": "/home/chinmayp/workspace/vessel_mae/diffusion_on_implicit_fn/pc_samples/kl_d256_m512_l4_d24_edm/occupancy/kl_d256_m512_l4_hunyuan/combined/baseline/epoch_inference",
    # },
    # {
    #     "setting": "conditional",
    #     "method": "ours",
    #     "real_folder": "/home/chinmayp/workspace/vessel_mae/implicit_fn_attempt/im_training/gt_distance_fields/occupancy/resolution_512",
    #     "generated_folder": "/home/chinmayp/workspace/vessel_mae/diffusion_on_implicit_fn/pc_samples/kl_d256_m512_l4_d24_edm/occupancy/kl_d256_m512_l4_hunyuan/combined/with_aug/epoch_inference",
    # },

    {
        "setting": "unconditional",
        "method": "shape2vec",
        "real_folder": "/home/chinmayp/workspace/vessel_mae/implicit_fn_attempt/im_training/gt_distance_fields/occupancy/resolution_512",
        "generated_folder": "/home/chinmayp/workspace/vessel_mae/diffusion_on_implicit_fn/pc_samples/kl_d256_m512_l4_d24_edm/occupancy/kl_d256_m512_l4_shape2vec/combined/baseline/epoch_inference_unconditional",
    },
    {
        "setting": "unconditional",
        "method": "hunyuan",
        "real_folder": "/home/chinmayp/workspace/vessel_mae/implicit_fn_attempt/im_training/gt_distance_fields/occupancy/resolution_512",
        "generated_folder": "/home/chinmayp/workspace/vessel_mae/diffusion_on_implicit_fn/pc_samples/kl_d256_m512_l4_d24_edm/occupancy/kl_d256_m512_l4_hunyuan/combined/baseline/epoch_inference_unconditional",
    },
    {
        "setting": "unconditional",
        "method": "ours",
        "real_folder": "/home/chinmayp/workspace/vessel_mae/implicit_fn_attempt/im_training/gt_distance_fields/occupancy/resolution_512",
        "generated_folder": "/home/chinmayp/workspace/vessel_mae/diffusion_on_implicit_fn/pc_samples/kl_d256_m512_l4_d24_edm/occupancy/kl_d256_m512_l4_hunyuan/combined/with_aug/epoch_inference_unconditional",
    },
]

SEGMENTATION_THRESHOLD = 0.5

# Use 3 for 26-connected foreground.
# Use 1 for 6-connected foreground.
OBJECT_CONNECTIVITY = 3

# To mirror your original PointNet metric script, this defaults to 50.
# Set to None to use every .nii/.nii.gz file in each folder.
MAX_NUM_SAMPLES: Optional[int] = None

SEARCH_RECURSIVELY = False

RANDOM_SEED = 42
N_BOOTSTRAP = 100


# ============================================================
# FAIL-FAST HELPERS
# ============================================================

def require(condition: bool, message: str):
    if not condition:
        raise RuntimeError(message)


def validate_config():
    require(len(EXPERIMENTS) > 0, "EXPERIMENTS is empty")

    require(
        OBJECT_CONNECTIVITY in (1, 3),
        "OBJECT_CONNECTIVITY must be 1 for 6-connected foreground "
        "or 3 for 26-connected foreground"
    )

    if MAX_NUM_SAMPLES is not None:
        require(
            isinstance(MAX_NUM_SAMPLES, int) and MAX_NUM_SAMPLES > 0,
            "MAX_NUM_SAMPLES must be None or a positive integer"
        )

    for i, exp in enumerate(EXPERIMENTS):
        for key in ["setting", "method", "real_folder", "generated_folder"]:
            require(key in exp, f"Experiment {i} is missing key: {key}")

        require(
            os.path.isdir(exp["real_folder"]),
            f"Real folder does not exist: {exp['real_folder']}"
        )
        require(
            os.path.isdir(exp["generated_folder"]),
            f"Generated folder does not exist: {exp['generated_folder']}"
        )


# ============================================================
# FILE LOADING
# ============================================================

def get_nifti_files(folder: str) -> List[str]:
    require(os.path.isdir(folder), f"Folder does not exist: {folder}")

    if SEARCH_RECURSIVELY:
        patterns = [
            os.path.join(folder, "**", "*.nii.gz"),
            os.path.join(folder, "**", "*.nii"),
        ]
    else:
        patterns = [
            os.path.join(folder, "*.nii.gz"),
            os.path.join(folder, "*.nii"),
        ]

    files = []
    for p in patterns:
        files.extend(glob.glob(p, recursive=SEARCH_RECURSIVELY))

    files = sorted(set(files))

    require(len(files) > 0, f"No .nii or .nii.gz files found in: {folder}")

    if MAX_NUM_SAMPLES is not None and len(files) > MAX_NUM_SAMPLES:
        files = files[:MAX_NUM_SAMPLES]

    return files


def load_binary_segmentation(nifti_file: str) -> np.ndarray:
    require(os.path.exists(nifti_file), f"File does not exist: {nifti_file}")

    img = nib.load(nifti_file)
    vol = img.get_fdata(dtype=np.float32)
    vol = np.squeeze(vol)

    require(
        vol.ndim == 3,
        f"{nifti_file}: expected a 3D volume after squeeze, got shape {vol.shape}"
    )

    require(
        np.all(np.isfinite(vol)),
        f"{nifti_file}: volume contains NaN or Inf values"
    )

    mask = vol > SEGMENTATION_THRESHOLD

    require(
        mask.any(),
        f"{nifti_file}: empty foreground after threshold > {SEGMENTATION_THRESHOLD}"
    )

    return mask.astype(bool, copy=False)


# ============================================================
# BETTI COMPUTATION FROM 3D SEGMENTATION VOLUME
# ============================================================

def get_background_connectivity(object_connectivity: int) -> int:
    """
    Use dual connectivity to avoid foreground/background topology paradoxes.

    If foreground is 26-connected, background is 6-connected.
    If foreground is 6-connected, background is 26-connected.
    """

    require(object_connectivity in (1, 3), "object_connectivity must be 1 or 3")

    if object_connectivity == 3:
        return 1
    else:
        return 3


def compute_beta0(mask: np.ndarray) -> int:
    """
    beta0 = number of connected foreground components.
    """

    require(mask.ndim == 3, f"mask must be 3D, got shape {mask.shape}")
    require(mask.any(), "mask has empty foreground")

    structure = ndimage.generate_binary_structure(3, OBJECT_CONNECTIVITY)
    _, num_components = ndimage.label(mask, structure=structure)

    return int(num_components)


def compute_beta2(mask: np.ndarray) -> int:
    """
    beta2 = number of enclosed background cavities.

    This is computed by padding the background with an outside region.
    Any background component not connected to the padded outside is a cavity.
    """

    require(mask.ndim == 3, f"mask must be 3D, got shape {mask.shape}")

    background = np.logical_not(mask)
    padded_background = np.pad(
        background,
        pad_width=1,
        mode="constant",
        constant_values=True,
    )

    background_connectivity = get_background_connectivity(OBJECT_CONNECTIVITY)
    structure = ndimage.generate_binary_structure(3, background_connectivity)

    labels, num_bg_components = ndimage.label(padded_background, structure=structure)

    outside_label = int(labels[0, 0, 0])
    require(outside_label > 0, "Could not identify outside background component")

    # The padded outside is one connected background component.
    # Every other background component is an enclosed cavity.
    beta2 = int(num_bg_components - 1)

    require(beta2 >= 0, f"Invalid beta2={beta2}")

    return beta2


def compute_betti_numbers_from_segmentation(mask: np.ndarray, source_name: str) -> Tuple[int, int, int, int, int]:
    """
    Computes Betti numbers for a 3D binary voxel segmentation.

    Euler relation in 3D:

        chi = beta0 - beta1 + beta2

    Therefore:

        beta1 = beta0 + beta2 - chi

    Returns:
        beta0, beta1, beta2, euler_characteristic, foreground_voxel_count
    """

    require(mask.ndim == 3, f"{source_name}: mask must be 3D, got shape {mask.shape}")
    require(mask.any(), f"{source_name}: empty foreground mask")

    foreground_voxel_count = int(mask.sum())

    beta0 = compute_beta0(mask)
    beta2 = compute_beta2(mask)

    chi = int(round(float(euler_number(mask, connectivity=OBJECT_CONNECTIVITY))))

    beta1 = int(beta0 + beta2 - chi)

    require(
        beta0 >= 1,
        f"{source_name}: invalid beta0={beta0}"
    )

    require(
        beta1 >= 0,
        f"{source_name}: invalid negative beta1={beta1}. "
        f"beta0={beta0}, beta2={beta2}, chi={chi}"
    )

    require(
        beta2 >= 0,
        f"{source_name}: invalid beta2={beta2}"
    )

    return beta0, beta1, beta2, chi, foreground_voxel_count


def load_betti_values_from_folder(folder: str) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    """
    Loads all NIfTI segmentation volumes from one folder and computes Betti values.

    Returns:
        beta0_values: shape [N]
        beta1_values: shape [N]
        per_file_rows: list of dictionaries for debugging/inspection
    """

    files = get_nifti_files(folder)

    beta0_values = []
    beta1_values = []
    per_file_rows = []

    for f in tqdm(files, desc=f"Computing Betti numbers: {os.path.basename(folder)}"):
        mask = load_binary_segmentation(f)

        beta0, beta1, beta2, chi, foreground_voxel_count = compute_betti_numbers_from_segmentation(
            mask=mask,
            source_name=f,
        )

        beta0_values.append(beta0)
        beta1_values.append(beta1)

        per_file_rows.append({
            "folder": folder,
            "file": f,
            "basename": os.path.basename(f),
            "beta0": beta0,
            "beta1": beta1,
            "beta2": beta2,
            "euler_characteristic": chi,
            "foreground_voxel_count": foreground_voxel_count,
        })

    beta0_values = np.asarray(beta0_values, dtype=np.float64)
    beta1_values = np.asarray(beta1_values, dtype=np.float64)

    require(beta0_values.ndim == 1, f"{folder}: beta0 array should be 1D")
    require(beta1_values.ndim == 1, f"{folder}: beta1 array should be 1D")
    require(len(beta0_values) > 0, f"{folder}: no beta0 values computed")
    require(len(beta1_values) > 0, f"{folder}: no beta1 values computed")
    require(len(beta0_values) == len(beta1_values), f"{folder}: beta0/beta1 count mismatch")
    require(np.all(np.isfinite(beta0_values)), f"{folder}: beta0 contains non-finite values")
    require(np.all(np.isfinite(beta1_values)), f"{folder}: beta1 contains non-finite values")

    return beta0_values, beta1_values, per_file_rows


# ============================================================
# DISTANCE MATRIX HELPERS
# ============================================================

def scalar_pairwise_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Pairwise absolute distance between scalar Betti values.

    x: shape [N]
    y: shape [M]

    Returns:
        D: shape [N, M]
        D[i, j] = abs(x[i] - y[j])
    """

    require(x.ndim == 1, f"x must be 1D, got shape {x.shape}")
    require(y.ndim == 1, f"y must be 1D, got shape {y.shape}")
    require(len(x) > 0, "x has zero samples")
    require(len(y) > 0, "y has zero samples")

    D = np.abs(x[:, None] - y[None, :]).astype(np.float64)

    require(np.all(np.isfinite(D)), "distance matrix contains non-finite values")
    require(np.all(D >= -1e-12), "distance matrix contains negative values")

    return D


def upper_triangle_mean(D: np.ndarray) -> float:
    n = D.shape[0]

    if n <= 1:
        return 0.0

    idx = np.triu_indices(n, 1)
    vals = D[idx]

    if vals.size == 0:
        return 0.0

    return float(vals.mean())


def symmetric_matrix_stats(D: np.ndarray) -> Tuple[float, float]:
    n = D.shape[0]

    if n <= 1:
        return 0.0, 0.0

    idx = np.triu_indices(n, 1)
    vals = D[idx]

    if vals.size == 0:
        return 0.0, 0.0

    return float(vals.mean()), float(vals.std())


def rectangular_matrix_stats(D: np.ndarray) -> Tuple[float, float]:
    if D.size == 0:
        return 0.0, 0.0

    return float(D.mean()), float(D.std())


# ============================================================
# MMD / COV LOGIC
# ============================================================

def energy_mmd_from_mats(
    D_rr: np.ndarray,
    D_gg: np.ndarray,
    D_rg: np.ndarray,
) -> float:
    """
    Same energy-distance MMD structure as the point-cloud script:

        2 * E[d(real, generated)]
        - E[d(real, real')]
        - E[d(generated, generated')]

    Here d is abs difference between scalar Betti values.
    """

    intra_real = upper_triangle_mean(D_rr)
    intra_gen = upper_triangle_mean(D_gg)
    inter = float(D_rg.mean()) if D_rg.size > 0 else 0.0

    val = 2.0 * inter - intra_real - intra_gen

    return float(max(val, 0.0))


def energy_mmd_std(
    D_rr: np.ndarray,
    D_gg: np.ndarray,
    D_rg: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> float:
    """
    Bootstrap std using the same resampling structure as the point-cloud script.
    """

    n_real, n_gen = D_rg.shape

    require(D_rr.shape == (n_real, n_real), f"D_rr shape mismatch: {D_rr.shape}")
    require(D_gg.shape == (n_gen, n_gen), f"D_gg shape mismatch: {D_gg.shape}")

    rng = np.random.default_rng(seed)
    samples = []

    for _ in range(n_bootstrap):
        idx_real = rng.integers(low=0, high=n_real, size=n_real, endpoint=False)
        idx_gen = rng.integers(low=0, high=n_gen, size=n_gen, endpoint=False)

        D_rr_boot = D_rr[np.ix_(idx_real, idx_real)]
        D_gg_boot = D_gg[np.ix_(idx_gen, idx_gen)]
        D_rg_boot = D_rg[np.ix_(idx_real, idx_gen)]

        mmd = (
            2.0 * float(D_rg_boot.mean())
            - upper_triangle_mean(D_rr_boot)
            - upper_triangle_mean(D_gg_boot)
        )

        samples.append(mmd)

    if len(samples) <= 1:
        return 0.0

    return float(np.std(samples, ddof=1))


def achlioptas_mmd_cov_from_generated_to_real(D_gr: np.ndarray) -> Tuple[float, float]:
    """
    Same generated -> real nearest-neighbor logic as the point-cloud script.

    D_gr shape:
        [num_generated, num_real]

    MMD:
        mean over generated samples of nearest real distance

    COV:
        number of unique real nearest neighbors selected by generated samples
        divided by number of real samples
    """

    require(D_gr.ndim == 2, f"D_gr must be 2D, got {D_gr.shape}")
    require(D_gr.shape[0] > 0, "D_gr has zero generated samples")
    require(D_gr.shape[1] > 0, "D_gr has zero real samples")

    nn_real_for_gen = D_gr.argmin(axis=1)
    mins = D_gr[np.arange(D_gr.shape[0]), nn_real_for_gen]

    mmd = float(mins.mean())
    cov = float(len(np.unique(nn_real_for_gen)) / D_gr.shape[1])

    return mmd, cov


def compute_single_betti_metric(
    real_values: np.ndarray,
    gen_values: np.ndarray,
    prefix: str,
    seed: int,
) -> Dict[str, float]:
    """
    Computes all metrics for either Betti0 or Betti1 individually.
    """

    require(real_values.ndim == 1, f"{prefix}: real_values must be 1D")
    require(gen_values.ndim == 1, f"{prefix}: gen_values must be 1D")
    require(len(real_values) > 0, f"{prefix}: no real samples")
    require(len(gen_values) > 0, f"{prefix}: no generated samples")

    D_rr = scalar_pairwise_distance(real_values, real_values)
    D_gg = scalar_pairwise_distance(gen_values, gen_values)
    D_rg = scalar_pairwise_distance(real_values, gen_values)
    D_gr = scalar_pairwise_distance(gen_values, real_values)

    for name, D in {
        "D_rr": D_rr,
        "D_gg": D_gg,
        "D_rg": D_rg,
        "D_gr": D_gr,
    }.items():
        require(np.all(np.isfinite(D)), f"{prefix}_{name} contains non-finite values")
        require(np.all(D >= -1e-12), f"{prefix}_{name} contains negative values")

    mmd_mean = energy_mmd_from_mats(D_rr, D_gg, D_rg)

    mmd_std = energy_mmd_std(
        D_rr=D_rr,
        D_gg=D_gg,
        D_rg=D_rg,
        n_bootstrap=N_BOOTSTRAP,
        seed=seed,
    )

    mmd_ach, cov = achlioptas_mmd_cov_from_generated_to_real(D_gr)

    rr_mean, rr_std = symmetric_matrix_stats(D_rr)
    gg_mean, gg_std = symmetric_matrix_stats(D_gg)
    rg_mean, rg_std = rectangular_matrix_stats(D_rg)

    return {
        f"{prefix}_mmd_mean": float(mmd_mean),
        f"{prefix}_mmd_std": float(mmd_std),
        f"{prefix}_mmd_ach": float(mmd_ach),
        f"{prefix}_cov": float(cov),

        f"{prefix}_rr_mean": float(rr_mean),
        f"{prefix}_rr_std": float(rr_std),
        f"{prefix}_gg_mean": float(gg_mean),
        f"{prefix}_gg_std": float(gg_std),
        f"{prefix}_rg_mean": float(rg_mean),
        f"{prefix}_rg_std": float(rg_std),

        f"real_{prefix}_mean": float(real_values.mean()),
        f"real_{prefix}_std": float(real_values.std()),
        f"real_{prefix}_min": float(real_values.min()),
        f"real_{prefix}_max": float(real_values.max()),

        f"gen_{prefix}_mean": float(gen_values.mean()),
        f"gen_{prefix}_std": float(gen_values.std()),
        f"gen_{prefix}_min": float(gen_values.min()),
        f"gen_{prefix}_max": float(gen_values.max()),
    }


def compute_betti0_betti1_metrics(
    real_beta0: np.ndarray,
    real_beta1: np.ndarray,
    gen_beta0: np.ndarray,
    gen_beta1: np.ndarray,
    seed: int,
) -> Dict[str, float]:
    """
    Computes Betti0 metrics and Betti1 metrics separately.

    No joint [Betti0, Betti1] metric is computed.
    """

    metrics = {}

    metrics.update(
        compute_single_betti_metric(
            real_values=real_beta0,
            gen_values=gen_beta0,
            prefix="betti0",
            seed=seed,
        )
    )

    metrics.update(
        compute_single_betti_metric(
            real_values=real_beta1,
            gen_values=gen_beta1,
            prefix="betti1",
            seed=seed,
        )
    )

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():
    validate_config()
    np.random.seed(RANDOM_SEED)

    rows = []
    betti_cache = {}

    for exp in EXPERIMENTS:
        setting_name = exp["setting"]
        method_name = exp["method"]
        real_folder = exp["real_folder"]
        generated_folder = exp["generated_folder"]

        print("\n" + "=" * 100)
        print(f"SETTING          : {setting_name}")
        print(f"METHOD           : {method_name}")
        print(f"REAL FOLDER      : {real_folder}")
        print(f"GENERATED FOLDER : {generated_folder}")
        print("=" * 100)

        if real_folder not in betti_cache:
            real_beta0, real_beta1, _ = load_betti_values_from_folder(real_folder)
            betti_cache[real_folder] = (real_beta0, real_beta1)
        else:
            real_beta0, real_beta1 = betti_cache[real_folder]

        if generated_folder not in betti_cache:
            gen_beta0, gen_beta1, _ = load_betti_values_from_folder(generated_folder)
            betti_cache[generated_folder] = (gen_beta0, gen_beta1)
        else:
            gen_beta0, gen_beta1 = betti_cache[generated_folder]

        print(f"Real samples      : {len(real_beta0)}")
        print(f"Generated samples : {len(gen_beta0)}")

        print(f"Real Betti0 mean/std      : {real_beta0.mean():.6f} / {real_beta0.std():.6f}")
        print(f"Generated Betti0 mean/std : {gen_beta0.mean():.6f} / {gen_beta0.std():.6f}")

        print(f"Real Betti1 mean/std      : {real_beta1.mean():.6f} / {real_beta1.std():.6f}")
        print(f"Generated Betti1 mean/std : {gen_beta1.mean():.6f} / {gen_beta1.std():.6f}")

        metrics = compute_betti0_betti1_metrics(
            real_beta0=real_beta0,
            real_beta1=real_beta1,
            gen_beta0=gen_beta0,
            gen_beta1=gen_beta1,
            seed=RANDOM_SEED,
        )

        row = {
            "setting": setting_name,
            "method": method_name,
            "real_folder": real_folder,
            "generated_folder": generated_folder,
            "n_real": len(real_beta0),
            "n_generated": len(gen_beta0),
            "segmentation_threshold": SEGMENTATION_THRESHOLD,
            "object_connectivity": OBJECT_CONNECTIVITY,
            "max_num_samples": MAX_NUM_SAMPLES if MAX_NUM_SAMPLES is not None else "all",
        }
        row.update(metrics)
        rows.append(row)

        print("\nRESULTS")
        print(f"  Betti0 MMD mean : {metrics['betti0_mmd_mean']:.6f}")
        print(f"  Betti0 MMD std  : {metrics['betti0_mmd_std']:.6f}")
        print(f"  Betti0 MMD Ach  : {metrics['betti0_mmd_ach']:.6f}")
        print(f"  Betti0 COV      : {metrics['betti0_cov']:.6f}")

        print(f"  Betti1 MMD mean : {metrics['betti1_mmd_mean']:.6f}")
        print(f"  Betti1 MMD std  : {metrics['betti1_mmd_std']:.6f}")
        print(f"  Betti1 MMD Ach  : {metrics['betti1_mmd_ach']:.6f}")
        print(f"  Betti1 COV      : {metrics['betti1_cov']:.6f}")

    require(len(rows) > 0, "No results were produced")

    out_dir = os.path.dirname(OUT_CSV)
    if out_dir != "":
        os.makedirs(out_dir, exist_ok=True)

    fieldnames = list(rows[0].keys())

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 100)
    print(f"Saved results to: {OUT_CSV}")
    print("=" * 100)


if __name__ == "__main__":
    main()