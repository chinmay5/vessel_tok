from __future__ import annotations

import os
import glob
from typing import Tuple, Optional, Dict, Any, List
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import nibabel as nib
from skimage.morphology import skeletonize
from skimage.measure import label, euler_number
from tqdm import tqdm
from scipy.ndimage import binary_fill_holes


def remove_small_components_voxels(mask: np.ndarray, min_voxels: int = 5, connectivity: int = 3) -> np.ndarray:
    """
    Remove connected components in a 3D binary mask that have fewer than min_voxels voxels.

    mask: 3D array-like (bool/0-1)
    connectivity:
      1 -> 6-connected (faces)
      2 -> 18-connected (faces+edges)
      3 -> 26-connected (faces+edges+corners)
    """
    seg = mask.astype(bool)
    lab = label(seg, connectivity=connectivity)
    if lab.max() == 0:
        return seg.astype(np.uint8)

    counts = np.bincount(lab.ravel())
    keep = np.ones_like(counts, dtype=bool)
    keep[0] = False  # background
    keep[counts < min_voxels] = False

    out = keep[lab]
    return out.astype(np.uint8)


def betti_numbers(img: np.ndarray) -> Tuple[int, int, int]:
    """
    Compute Betti numbers (b0, b1, b2) for a 3D binary image using:
        Euler = b0 - b1 + b2  =>  b1 = b0 + b2 - Euler

    Connectivity convention:
      - Foreground 26-connected (connectivity=3)
      - Background 6-connected (connectivity=1)
    """
    img = np.asarray(img)
    img = np.squeeze(img)
    assert img.ndim == 3, f"Expected 3D after squeeze, got shape {img.shape}"

    unique_vals = np.unique(img)
    assert set(unique_vals).issubset({0, 1}), f"Expected binary image, got values {unique_vals[:10]}"

    padded = np.pad(img, pad_width=1, mode="constant", constant_values=0)

    N6 = 1
    N26 = 3

    _, b0 = label(padded, return_num=True, connectivity=N26)
    euler_char = euler_number(padded, connectivity=N26)

    _, b2 = label(1 - padded, return_num=True, connectivity=N6)
    b2 -= 1  # remove the outside component

    b1 = b0 + b2 - euler_char
    return int(b0), int(b1), int(b2)


def _load_and_binarize(path: str, thr: float = 0.5) -> np.ndarray:
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj)
    arr = np.squeeze(arr)
    return (arr > thr).astype(np.uint8)


def _skeletonize_and_prune(bin_seg: np.ndarray, min_skel_voxels: int = 5, connectivity: int = 3) -> np.ndarray:
    """
    Pipeline step 2 + 3:
      - skeletonize_3d
      - remove small components on the skeleton
    """
    skel = skeletonize(bin_seg.astype(np.uint8)).astype(np.uint8)
    skel = remove_small_components_voxels(skel, min_voxels=min_skel_voxels, connectivity=connectivity)
    return skel


def _process_one(seg_path: str, gt_dir: str, thr: float = 0.5, min_skel_voxels: int = 5) -> Optional[Dict[str, Any]]:
    base = os.path.basename(seg_path)
    gt_path = os.path.join(gt_dir, base)
    if not os.path.exists(gt_path):
        return None

    # 1) load + binarize
    seg = _load_and_binarize(seg_path, thr=thr)
    gt = _load_and_binarize(gt_path, thr=thr)

    # 1.a) Binary fill holes
    seg = binary_fill_holes(seg).astype(np.uint8)


    # 2) skeletonize_3d, 3) remove components < 5 voxels (on skeleton)
    seg_skel = _skeletonize_and_prune(seg, min_skel_voxels=min_skel_voxels, connectivity=3)
    gt_skel = _skeletonize_and_prune(gt, min_skel_voxels=min_skel_voxels, connectivity=3)

    # 4) compute Betti on cleaned skeletons
    b0_s, b1_s, b2_s = betti_numbers(seg_skel)
    b0_g, b1_g, b2_g = betti_numbers(gt_skel)

    return {
        "filename": base,
        "b0_pred_skel": b0_s,
        "b1_pred_skel": b1_s,
        "b2_pred_skel": b2_s,
        "b0_gt_skel": b0_g,
        "b1_gt_skel": b1_g,
        "b2_gt_skel": b2_g,
        "b0_diff": int(np.abs(b0_s - b0_g)),
        "b1_diff": int(np.abs(b1_s - b1_g)),
        "b2_diff": int(np.abs(b2_s - b2_g)),
        "pred_skel_voxels": int(seg_skel.sum()),
        "gt_skel_voxels": int(gt_skel.sum()),
    }


seg_gt_folder_loc = "/shares/menze.dqbm.uzh/chinmay/model_output/vessel_mae/implicit_fn/gt_distance_fields/occupancy/resolution_512/"
seg_our_folder_loc = "/shares/menze.dqbm.uzh/chinmay/model_output/vessel_mae/implicit_fn/pc_samples/occupancy/kl_d256_m512_l4_hunyuan/combined/with_aug/test_check/epoch_inference_res_512/"


def main():
    thr = 0.5
    min_skel_voxels = 2 

    all_seg_files = sorted(glob.glob(os.path.join(seg_our_folder_loc, "*.nii.gz")))
    if not all_seg_files:
        raise FileNotFoundError(f"No .nii.gz found in: {seg_our_folder_loc}")

    max_workers = min(os.cpu_count() or 1, 32)

    # Avoid oversubscription in worker processes
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    results: List[Dict[str, Any]] = []
    missing_gt = 0

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [
            ex.submit(_process_one, p, seg_gt_folder_loc, thr, min_skel_voxels)
            for p in all_seg_files
        ]

        for fut in tqdm(as_completed(futures), total=len(futures), desc="Betti on cleaned skeletons (parallel)"):
            out = fut.result()
            if out is None:
                missing_gt += 1
            else:
                results.append(out)

    if not results:
        raise RuntimeError("No results computed (are GT files missing?)")

    b0_diff = np.array([r["b0_diff"] for r in results], dtype=np.float64)
    b1_diff = np.array([r["b1_diff"] for r in results], dtype=np.float64)
    b2_diff = np.array([r["b2_diff"] for r in results], dtype=np.float64)

    b0_gt = np.array([r["b0_gt_skel"] for r in results], dtype=np.float64)
    b1_gt = np.array([r["b1_gt_skel"] for r in results], dtype=np.float64)
    b2_gt = np.array([r["b2_gt_skel"] for r in results], dtype=np.float64)

    b0_pred = np.array([r["b0_pred_skel"] for r in results], dtype=np.float64)
    b1_pred = np.array([r["b1_pred_skel"] for r in results], dtype=np.float64)
    b2_pred = np.array([r["b2_pred_skel"] for r in results], dtype=np.float64)

    print("\nAbsolute Betti errors on cleaned skeletons (|pred - gt|):")
    print(f"Mean |B0 diff|: {b0_diff.mean():.4f}")
    print(f"Mean |B1 diff|: {b1_diff.mean():.4f}")
    print(f"Mean |B2 diff|: {b2_diff.mean():.4f}")

    print("\nGT skeleton Betti numbers:")
    print(f"Mean B0: {b0_gt.mean():.4f}, Mean B1: {b1_gt.mean():.4f}, Mean B2: {b2_gt.mean():.4f}")

    print("\nPred skeleton Betti numbers:")
    print(f"Mean B0: {b0_pred.mean():.4f}, Mean B1: {b1_pred.mean():.4f}, Mean B2: {b2_pred.mean():.4f}")

    if missing_gt > 0:
        print(f"\nWARNING: Missing GT for {missing_gt} files (skipped).")


if __name__ == "__main__":
    main()

