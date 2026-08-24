import numpy as np
import pyvista as pv
import pickle
import os

def load_scaled_vtp(filename: str) -> pv.DataSet:
    mesh = pv.read(filename)
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds

    # 2) Compute center of the bounding box
    center = np.array([
        (xmax + xmin) / 2.0,
        (ymax + ymin) / 2.0,
        (zmax + zmin) / 2.0
    ], dtype=float)

    # 3) Translate so center → origin
    mesh.points -= center

    # 4) Compute half‐extents, then pick the largest one for isotropic scale
    half_extents = np.array([
        (xmax - xmin) / 2.0,
        (ymax - ymin) / 2.0,
        (zmax - zmin) / 2.0
    ], dtype=float)
    scale = half_extents.max()
    mesh.points /= scale  # now all coords ∈ [−1,1], aspect ratio preserved
    # Let us use a fixed radius value for occupancy. This gives a notion of thickness to the centerlines
    if 'avg_radius' in mesh.cell_data:
        scaled_radius = mesh.cell_data['avg_radius'] / scale
        mesh.cell_data['avg_radius'] = scaled_radius
    return mesh

with open("stats.pkl", "rb") as file:
    error_with_name = pickle.load(file)

    
# We collect the data
error_with_size_and_filename = []
base_dir = "/mnt/elephant/chinmay/centerlines_dataset/all_centerlines"
for filename, _, cl_val in error_with_name:
    error_with_size_and_filename.append(
                (filename.split("_")[0], load_scaled_vtp(os.path.join(base_dir, os.path.basename(filename))).points.shape[0], float(cl_val))
            )

# Select samples that belong only to ATM
all_atm_samples = [x for x in error_with_size_and_filename if "ATM" in x[0]]
all_costa_samples = [x for x in error_with_size_and_filename if "COSTA" in x[0]]
#print(all_atm_samples)
#print(all_hipas_samples)

# Filter to include ATM samples with more than 8000 nodes.
selected_atm_samples = [x for x in all_atm_samples if x[1] > 5500]
selected_costa_samples = [x for x in all_costa_samples if x[1] > 5500]

print(selected_atm_samples)
print(selected_costa_samples)

# Now we compute the mean and median error for these samples
atm_cl_dice_value = [x[2] for x in selected_atm_samples]
costa_cl_dice_value = [x[2] for x in selected_costa_samples]

# Now we compute the mean and variance of the loss values.
print("ATM results")
print(np.mean(atm_cl_dice_value), np.var(atm_cl_dice_value))
print("COSTA results")
print(np.mean(costa_cl_dice_value), np.var(costa_cl_dice_value))

# Let us also compute values when less than 8000 nodes.

small_atm_samples = [x for x in all_atm_samples if x[1] < 5500]
small_costa_samples = [x for x in all_costa_samples if x[1] < 5500]

print(small_atm_samples)
print(small_costa_samples)

# Now we compute the mean and median error for these samples
atm_small_cl_dice_value = [x[2] for x in small_atm_samples]
costa_small_cl_dice_value = [x[2] for x in small_costa_samples]

# Now we compute the mean and variance of the loss values.
print("Results when looking at samples less than 8k nodes")
print("ATM results")
print(np.mean(atm_small_cl_dice_value), np.var(atm_small_cl_dice_value))
print("COSTA results")
print(np.mean(costa_small_cl_dice_value), np.var(costa_small_cl_dice_value))


