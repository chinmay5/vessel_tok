"""
Script to:
  1) Load individual kidney chunks at 150^3
  2) Apply inverse normalization per chunk
  3) Stitch all chunks into a single large voxel volume
"""

import glob
import os
import re

import numpy as np
import nibabel as nib
from scipy import ndimage
from scipy.ndimage import affine_transform
from tqdm import tqdm


# -------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------
BASE_PATH = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks"

RENDERING_PATH = os.path.join(BASE_PATH, "renderings")   # GT chunks (150^3)
PREDICTION_PATH = os.path.join(BASE_PATH, "predictions") # Predicted chunks (150^3)
# We have more predictions from other baseline methods
PREDICTION_HUNYUAN_BASELINE_PATH = os.path.join(BASE_PATH, "predictions_baseline", "hunyuan_baseline")
PREDICTION_SHAPE2VEC_PATH = os.path.join(BASE_PATH, "predictions_baseline", "shape2vec_baseline")

OUTPUT_PATH = os.path.join(BASE_PATH, "stitched_kidney_voxels")

AFFINE_INFO_FILE = os.path.join(RENDERING_PATH, "translation_dict.npy")

GT_OUTPUT_DIR = os.path.join(OUTPUT_PATH, "gt_chunks_150")
PRED_OUTPUT_DIR = os.path.join(OUTPUT_PATH, "pred_chunks_150")
PRED_HUNYUAN_OUTPUT_DIR = os.path.join(OUTPUT_PATH, "pred_chunks_hunyuan_baseline")
PRED_SHAPE2VEC_OUTPUT_DIR = os.path.join(OUTPUT_PATH, "pred_chunks_shape2vec_baseline")

# Let us ensure the directories exist
os.makedirs(GT_OUTPUT_DIR, exist_ok=True)
os.makedirs(PRED_OUTPUT_DIR, exist_ok=True)
os.makedirs(PRED_HUNYUAN_OUTPUT_DIR, exist_ok=True)
os.makedirs(PRED_SHAPE2VEC_OUTPUT_DIR, exist_ok=True)

# All chunks now are 150^3
CHUNK_SIZE = 150
EMPTY_CHUNK_SHAPE = (CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE)

# Factor to convert 'center' from real units to voxel indices in 150^3 grid.
# Set this to whatever is appropriate for your pipeline.
CENTER_TO_VOX_FACTOR = 1.0  # <-- YOU MAY NEED TO CHANGE THIS


# -------------------------------------------------------------------------
# Inverse normalization per chunk
# -------------------------------------------------------------------------
def undo_normalization(volume, scale, center_real):
    """
    Undo translation from normalized space [-1, 1] to voxel space [0, 150].
    
    The 'center' represents the translation in normalized coordinates.
    We need to shift the volume back by converting center from [-1, 1] to voxel units.
    
    For a 150^3 chunk:
        - center in [-1, 1] corresponds to voxel shift
        - voxel_shift = center * (CHUNK_SIZE / 2)
        - We apply inverse shift: output_coord = input_coord - voxel_shift
    
    SciPy's affine_transform uses: input_coord = A @ output_coord + b
    For pure translation: A = I (identity), b = voxel_shift
    """
    vol = volume.astype(np.float32)
    
    center_normalized = np.array(center_real, dtype=np.float32)
    voxel_shift = center_normalized * (CHUNK_SIZE / 2.0)
    
    print(f"    Center (normalized): {center_normalized}")
    print(f"    Voxel shift: {voxel_shift}")
    
    # input_coord = A @ output_coord + b
    A = np.eye(3, dtype=np.float32)  # identity matrix
    b = -voxel_shift
    
    output_shape = vol.shape  # still 150^3
    
    vol_undo = affine_transform(
        vol,
        matrix=A,
        offset=b,
        output_shape=output_shape,
        order=0,        # nearest neighbour for binary data
        mode="constant",
        cval=0.0,
    )
    
    # Back to binary, and use uint8 to save memory
    return (vol_undo > 0.5).astype(np.uint8)


# -------------------------------------------------------------------------
# IO helpers
# -------------------------------------------------------------------------
def load_voxel_grid(filepath):
    """Load NIfTI voxel grid and return as numpy array."""
    nifti_image = nib.load(filepath)
    return nifti_image.get_fdata()


def save_voxel_grid(volume, filepath):
    """Save numpy array as NIfTI file (uint8, identity affine)."""
    vol_uint8 = volume.astype(np.uint8)
    nifti_image = nib.Nifti1Image(vol_uint8, affine=np.eye(4))
    nifti_image.set_data_dtype(np.uint8)
    nib.save(nifti_image, filepath)
    print(f"Saved voxel grid to: {filepath}")


def create_empty_chunk():
    """Create empty voxel grid for chunks with no data."""
    return np.zeros(EMPTY_CHUNK_SHAPE, dtype=np.uint8)


# -------------------------------------------------------------------------
# Per-chunk processing: inverse normalization and saving
# -------------------------------------------------------------------------
def process_chunk(vtp_filename, affine_metadata):
    """
    Process a single kidney chunk: load prediction + GT, denormalize, and return.

    Parameters
    ----------
    vtp_filename : str
        Name of the VTP file being processed (key in affine_metadata_dict).
    affine_metadata : dict
        Dictionary containing 'center', 'scale', 'half_extents', etc.

    Returns
    -------
    tuple
        (denormalized_prediction, denormalized_ground_truth)
    """
    center = affine_metadata.get("center")
    half_extents = affine_metadata.get("half_extents")
    scale = affine_metadata.get("scale")

    # Empty chunk: no center/scale/half_extents
    if center is None or half_extents is None or scale is None:
        print(f"Empty chunk for {vtp_filename} - creating empty voxel grids.")
        return create_empty_chunk(), create_empty_chunk(), create_empty_chunk(), create_empty_chunk()

    print(f"\nProcessing: {vtp_filename}")
    print(f"  Center (real units): {center}")
    print(f"  Half-extents: {half_extents}")
    print(f"  Scale (per axis, real/150-grid): {scale}")

    # Load prediction chunk (150^3)
    pred_filename = vtp_filename.replace(".vtp", ".nii.gz")
    pred_filepath = os.path.join(PREDICTION_PATH, pred_filename)
    print(f"  Loading prediction: {pred_filepath}")
    pred_volume = load_voxel_grid(pred_filepath)
    print(f"  Prediction shape: {pred_volume.shape}")

    # Load baseline predictions
    pred_hunyuan_filepath = os.path.join(PREDICTION_HUNYUAN_BASELINE_PATH, pred_filename)
    pred_hunyuan_volume = load_voxel_grid(pred_hunyuan_filepath)
    pred_shape2vec_filepath = os.path.join(PREDICTION_SHAPE2VEC_PATH, pred_filename)
    pred_shape2vec_volume = load_voxel_grid(pred_shape2vec_filepath)

    # Load ground truth chunk (150^3)
    gt_filename = vtp_filename.replace(".vtp", ".nii.gz")
    gt_filepath = os.path.join(RENDERING_PATH, gt_filename)
    print(f"  Loading ground truth: {gt_filepath}")
    gt_volume = load_voxel_grid(gt_filepath)
    print(f"  Ground truth shape: {gt_volume.shape}")

    # Sanity check: shapes should be 150^3
    if pred_volume.shape != (CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE):
        print(f"WARNING: prediction shape {pred_volume.shape} != {EMPTY_CHUNK_SHAPE}")
    if gt_volume.shape != (CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE):
        print(f"WARNING: ground truth shape {gt_volume.shape} != {EMPTY_CHUNK_SHAPE}")

    # Apply inverse normalization *per chunk*
    denormalized_pred = undo_normalization(pred_volume, scale=scale, center_real=center)
    denormalized_gt = undo_normalization(gt_volume, scale=scale, center_real=center)

    denormalized_pred_hunyuan = undo_normalization(pred_hunyuan_volume, scale=scale, center_real=center)
    denormalized_pred_shape2vec = undo_normalization(pred_shape2vec_volume, scale=scale, center_real=center)

    return denormalized_pred, denormalized_gt, denormalized_pred_hunyuan, denormalized_pred_shape2vec


def affine_chunk_transformation():
    """Main processing pipeline for per-chunk inverse normalization & saving."""
    # Create output directories
    os.makedirs(GT_OUTPUT_DIR, exist_ok=True)
    os.makedirs(PRED_OUTPUT_DIR, exist_ok=True)

    # Load affine transformation metadata
    print(f"Loading affine information from: {AFFINE_INFO_FILE}")
    affine_metadata_dict = np.load(AFFINE_INFO_FILE, allow_pickle=True).item()

    # Process each chunk
    for vtp_filename, affine_metadata in tqdm(affine_metadata_dict.items(), desc="Processing chunks"):
        denormalized_pred, denormalized_gt, denormalized_pred_hunyuan, denormalized_pred_shape2vec = process_chunk(vtp_filename, affine_metadata)

        # Save prediction
        pred_output_path = os.path.join(PRED_OUTPUT_DIR, vtp_filename.replace(".vtp", ".nii.gz"))
        save_voxel_grid(denormalized_pred, pred_output_path)

        pred_hunyuan_output_path = os.path.join(PRED_HUNYUAN_OUTPUT_DIR, vtp_filename.replace(".vtp", ".nii.gz"))
        save_voxel_grid(denormalized_pred_hunyuan, pred_hunyuan_output_path)

        pred_shape2vec_output_path = os.path.join(PRED_SHAPE2VEC_OUTPUT_DIR, vtp_filename.replace(".vtp", ".nii.gz"))
        save_voxel_grid(denormalized_pred_shape2vec, pred_shape2vec_output_path)

        # Save ground truth
        gt_output_path = os.path.join(GT_OUTPUT_DIR, vtp_filename.replace(".vtp", ".nii.gz"))
        save_voxel_grid(denormalized_gt, gt_output_path)


# -------------------------------------------------------------------------
# Parsing start coordinates from filenames for stitching
# -------------------------------------------------------------------------
def parse_start_coords(filename):
    """
    Parse x_start, y_start, z_start from a filename like:
        cropped_mesh_150_300_0_graph.nii.gz
    """
    base = os.path.basename(filename)
    m = re.match(r"cropped_mesh_(\d+)_(\d+)_(\d+)_graph\.nii\.gz$", base)
    if m is None:
        raise ValueError(f"Filename does not match pattern: {filename}")
    x_start = int(m.group(1))
    y_start = int(m.group(2))
    z_start = int(m.group(3))
    return x_start, y_start, z_start


# -------------------------------------------------------------------------
# Final merging of chunks into a single volume (all 150^3)
# -------------------------------------------------------------------------
def build_merged_volume(
    input_glob: str,
    output_path: str,
    chunk_size: int = CHUNK_SIZE,
):
    # 1) Collect files
    files = sorted(glob.glob(input_glob))
    if not files:
        raise RuntimeError(f"No files found for pattern: {input_glob}")

    print(f"Found {len(files)} chunk files for merging.")

    # 2) Assume all chunks are 150^3, read shape from first file
    first_img = nib.load(files[0])
    shape = first_img.shape
    if shape != (chunk_size, chunk_size, chunk_size):
        print(f"WARNING: first chunk shape {shape} != expected {(chunk_size, chunk_size, chunk_size)}")
    cx, cy, cz = shape
    print(f"Chunk shape: {shape}")

    # We'll just use identity for the merged affine
    ref_affine = np.eye(4)

    # 3) Compute tile indices and global shape
    chunk_infos = []  # list of (filename, tile_x, tile_y, tile_z)

    max_tile_x = -1
    max_tile_y = -1
    max_tile_z = -1

    for f in files:
        img = nib.load(f)
        data_shape = img.shape
        if data_shape != shape:
            print(f"Skipping {f}: shape {data_shape} != {shape}")
            continue

        x0, y0, z0 = parse_start_coords(f)

        chunk_infos.append((f, x0, y0, z0))

        max_tile_x = max(max_tile_x, x0)
        max_tile_y = max(max_tile_y, y0)
        max_tile_z = max(max_tile_z, z0)

    if not chunk_infos:
        raise RuntimeError("No valid chunks found for merging.")

    global_shape = (
        max_tile_x + cx,
        max_tile_y + cy,
        max_tile_z + cz,
    )
    print(f"Global merged volume shape: {global_shape}")

    # 4) Allocate global volume
    merged = np.zeros(global_shape, dtype=np.uint8)

    # 5) Place each chunk
    for f, x0, y0, z0 in chunk_infos:
        print(f"Placing chunk {os.path.basename(f)} at tile ({x0}, {y0}, {z0})")

        img = nib.load(f)
        data = img.get_fdata()
        if data.shape != shape:
            print(f"Skipping {f}: shape {data.shape} != {shape}")
            continue

        data_bin = (data > 0).astype(np.uint8)

        x1 = x0 + cx
        y1 = y0 + cy
        z1 = z0 + cz

        merged[x0:x1, y0:y1, z0:z1] = np.maximum(
            merged[x0:x1, y0:y1, z0:z1],
            data_bin,
        )

    # 6) Save merged volume as NIfTI
    merged_img = nib.Nifti1Image(merged, affine=ref_affine)
    merged_img.set_data_dtype(np.uint8)
    nib.save(merged_img, output_path)
    print(f"Saved merged volume to: {output_path}")

###########################################################################
# A utility function to remove the tiny islands.
############################################################################

def remove_small_islands_nifti(
    in_path: str,
    out_path: str,
    min_size: int = 1000,
    connectivity: int = 1,
    keep_largest: bool = False,
):
    """
    Remove small connected components from a binary NIfTI volume.

    Parameters
    ----------
    in_path : str
        Path to input NIfTI file (binary mask, but will be binarized internally).
    out_path : str
        Path where the cleaned NIfTI will be saved.
    min_size : int, optional
        Minimum number of voxels to KEEP for each connected component.
        Components smaller than this will be removed.
        Ignored if `keep_largest=True`.
    connectivity : int, optional
        Connectivity for 3D components:
        - 1 -> 6-connected
        - 2 -> 18-connected
        - 3 -> 26-connected
    keep_largest : bool, optional
        If True, ignore `min_size` and keep only the single largest component.
    """
    # --- Load image ---
    img = nib.load(in_path)
    data = img.get_fdata()
    # Binarize (robust in case there are non-exact 0/1 values)
    mask = data > 0.5

    # --- Connected components ---
    struct = ndimage.generate_binary_structure(rank=3, connectivity=connectivity)
    labels, num_labels = ndimage.label(mask, structure=struct)

    
    # Count voxels per label (labels start at 1; 0 is background)
    counts = np.bincount(labels.ravel())

    if keep_largest:
        counts[0] = 0  # ignore background
        largest_label = counts.argmax()
        cleaned = labels == largest_label
    else:
        # Keep labels with at least `min_size` voxels
        big_enough = counts >= min_size
        big_enough[0] = False  # background always false
        cleaned = big_enough[labels]

    # --- Save result as uint8 NIfTI with same affine/header ---
    cleaned = cleaned.astype(np.uint8)  # 0/1
    new_header = img.header.copy()
    new_header.set_data_dtype(np.uint8)

    cleaned_img = nib.Nifti1Image(cleaned, affine=img.affine, header=new_header)
    nib.save(cleaned_img, out_path)

    print(
        f"Saved cleaned mask to {out_path} "
        f"(original voxels: {int(mask.sum())}, cleaned voxels: {int(cleaned.sum())})"
    )



# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
if __name__ == "__main__":
    # 1) Per-chunk inverse normalization + save normalized chunks (150^3)
    affine_chunk_transformation()

    # 2) Stitch predictions
    build_merged_volume(
        input_glob=os.path.join(PRED_OUTPUT_DIR, "cropped_mesh_*_graph.nii.gz"),
        output_path=os.path.join(OUTPUT_PATH, "merged_kidney_prediction.nii.gz"),
    )

    # 3) Stitch ground truth
    build_merged_volume(
        input_glob=os.path.join(GT_OUTPUT_DIR, "cropped_mesh_*_graph.nii.gz"),
        output_path=os.path.join(OUTPUT_PATH, "merged_kidney_ground_truth.nii.gz"),
    )

    # 4) Stitching hunyuan predictions
    build_merged_volume(
        input_glob=os.path.join(PRED_HUNYUAN_OUTPUT_DIR, "cropped_mesh_*_graph.nii.gz"),
        output_path=os.path.join(OUTPUT_PATH, "merged_kidney_prediction_hunyuan.nii.gz"),
    )

    # 5) Stitching shape2vec predictions
    build_merged_volume(
        input_glob=os.path.join(PRED_SHAPE2VEC_OUTPUT_DIR, "cropped_mesh_*_graph.nii.gz"),
        output_path=os.path.join(OUTPUT_PATH, "merged_kidney_prediction_shape2vec_baseline.nii.gz"),
    )

    # Let us call a tiny post processing module on each of the merged outputs
    merged_files = [
        os.path.join(OUTPUT_PATH, "merged_kidney_prediction.nii.gz"),
        os.path.join(OUTPUT_PATH, "merged_kidney_prediction_hunyuan.nii.gz"),
        os.path.join(OUTPUT_PATH, "merged_kidney_prediction_shape2vec_baseline.nii.gz"),
    ]   
    for merged_file in merged_files:
        output_cleaned_file = merged_file.replace(".nii.gz", "_cleaned.nii.gz")
        remove_small_islands_nifti(
            in_path=merged_file,
            out_path=output_cleaned_file,
            min_size=100,
            connectivity=3,
            keep_largest=False,
        )