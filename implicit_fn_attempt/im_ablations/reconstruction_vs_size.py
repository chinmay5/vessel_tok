import matplotlib.pyplot as plt
import pickle
from collections import defaultdict
import re
import os

def clean_label(lbl) -> str:
    # keep only letters, make lowercase
    return re.sub(r"[^A-Za-z]+", "", str(lbl)).lower()

with open("stats.pkl", "rb") as file:
    error_with_name = pickle.load(file)


import numpy as np
import pyvista as pv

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


# Load the actual size since the first element currently is file names.

error_with_size = []
base_dir = "/mnt/elephant/chinmay/centerlines_dataset/all_centerlines"
for filename, _, cl_val in error_with_name:
    error_with_size.append(
                (clean_label(filename.split("_")[0]), load_scaled_vtp(os.path.join(base_dir, os.path.basename(filename))).points.shape[0], float(cl_val))
            )

# Each item: (label, size, loss)
error_with_size = sorted(error_with_size, key=lambda t: t[1])

by_label = defaultdict(list)
for label, size, loss in error_with_size:
    by_label[clean_label(label)].append((size, 1 - loss))  # We are looking for the loss but the dictionary stores the actual scores.

fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)

for label, pts in by_label.items():
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.scatter(
        xs, ys,
        s=35,
        alpha=0.65,
        linewidths=0.6,
        edgecolors="white",
        label=label,
    )

ax.set_title("clDice loss vs Number of nodes", fontsize=16, pad=10)
ax.set_xlabel("Number of nodes", fontsize=13)
ax.set_ylabel("clDice loss (lower is better)", fontsize=13)

ax.grid(True, which="major", alpha=0.25)
ax.minorticks_on()
ax.grid(True, which="minor", alpha=0.10)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.set_ylim(0.0, 1.02)
#ax.legend(fontsize=10, frameon=False)
ax.legend(
    loc="lower left",
    bbox_to_anchor=(0.02, 0.02),  # nudge inside the axes
    frameon=True,
    fancybox=True,
    framealpha=0.95,              # near-opaque
    edgecolor="0.3",
    facecolor="white",
    fontsize=10,
    title=None
)


plt.tight_layout()
plt.savefig("recons_vs_size.png", dpi=512)
plt.show()

