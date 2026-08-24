import os
import pyvista as pv
import numpy as np
from tqdm import tqdm

from environment_setup import load_config
from implicit_fn_attempt.im_ood_checks.create_ood_samples import HalfSurfaceRenderer

vtp_path = "/mnt/elephant/supro/dataset/all_graph_data/HR_kidney/voreen/voreen_output/kidney_3_sparse_graph.vtp"
cropped_kidney_graph_save_path = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/vtp_files/"
cropped_kidney_rendering_save_path = "/mnt/elephant/chinmay/centerlines_dataset/downstream_tasks_dataset/kidney_ood_chunks/renderings/"
# Make sure the save directories exist
os.makedirs(cropped_kidney_graph_save_path, exist_ok=True)
os.makedirs(cropped_kidney_rendering_save_path, exist_ok=True)


def use_bbox_normalization(mesh):
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds

    # 2) Compute center of the bounding box
    center = np.array([
        (xmax + xmin) / 2.0,
        (ymax + ymin) / 2.0,
        (zmax + zmin) / 2.0
    ], dtype=float)
    scale = 1.0  # default scale
    # 3) Translate so center → origin
    mesh.points -= center
    # scale = 1.0  # default scale
    # 4) Compute half‐extents, then pick the largest one for isotropic scale
    half_extents = np.array([
        (xmax - xmin) / 2.0,
        (ymax - ymin) / 2.0,
        (zmax - zmin) / 2.0
    ], dtype=float)
    # scale = half_extents.max()
    # mesh.points /= scale  # now all coords ∈ [−1,1], aspect ratio preserved
    return {"center": center, "scale": scale, "half_extents": half_extents}



def create_kidney_chunks():
    # load the vtp file
    mesh = pv.read(vtp_path).clean().extract_surface()
    points = mesh.points
    lines = mesh.lines
    mesh.points = points - np.min(points, axis=0)
    points = mesh.points

    print("Loaded mesh from:", mesh)

    print("Points shape:", points.shape)
    print("Lines shape:", lines.shape)

    # find span of x, y, z
    x_min, x_max = np.min(points[:, 0]), np.max(points[:, 0])
    y_min, y_max = np.min(points[:, 1]), np.max(points[:, 1])
    z_min, z_max = np.min(points[:, 2]), np.max(points[:, 2])

    patch_size = (150, 150, 150)  # example patch size in x, y, z
    total_shape = (x_max - x_min, y_max - y_min, z_max - z_min)

    print("Total shape:", total_shape, "Patch size:", patch_size, "Min coords:", (x_min, y_min, z_min))

    crop_list = []
    num_cord_list = []
    empty_box = 0
    # Save the extra translation for each of the files as a dictionary that can be saved as a npy
    translation_dict = {}
    # extract non-overlapping patches
    for x_start in tqdm(range(int(x_min), int(x_max), patch_size[0]), desc="Cropping in X"):
        for y_start in range(int(y_min), int(y_max), patch_size[1]):
            for z_start in range(int(z_min), int(z_max), patch_size[2]):

                x_end = min(x_start + patch_size[0], x_max)
                y_end = min(y_start + patch_size[1], y_max)
                z_end = min(z_start + patch_size[2], z_max)

                #use pyvista crop to crop the mesh
                cropped_mesh = mesh.clip_box([x_start, x_end, y_start, y_end, z_start, z_end], invert=False).clean().extract_surface()
                cropped_points = 2.0*(cropped_mesh.points - np.array([x_start, y_start, z_start]))/np.array(patch_size) - 1.0
                cropped_mesh.points = cropped_points

                crop_num_points = cropped_mesh.points.shape[0]

                # if the cropped mesh has points, save the crop coordinates
                if crop_num_points > 0:
                    print(f"num points in crop ({x_start},{y_start},{z_start}) to ({x_end},{y_end},{z_end}):", crop_num_points)
                    #print min max of cropped_points
                    print("Cropped points min:", np.min(cropped_points, axis=0), "max:", np.max(cropped_points, axis=0))
                    # Normalize the cropped mesh using bbox normalization
                    normalization_info = use_bbox_normalization(mesh=cropped_mesh)
                    print("After translation, cropped points min:", np.min(cropped_mesh.points, axis=0), "max:", np.max(cropped_mesh.points, axis=0))
                    crop_list.append(cropped_mesh)
                    num_cord_list.append(crop_num_points)
                    # save the cropped mesh as vtp
                    # save the cropped mesh to a vtp file
                    cropped_mesh_path = os.path.join(cropped_kidney_graph_save_path, f"cropped_mesh_{x_start}_{y_start}_{z_start}_graph.vtp")
                    cropped_mesh.save(cropped_mesh_path)
                else:
                    empty_box += 1
                    normalization_info = {
                        "center": None,
                        "scale": None,
                        "half_extents": None
                    }
                # save the translation
                translation_dict[f"cropped_mesh_{x_start}_{y_start}_{z_start}_graph.vtp"] = normalization_info

    print("Number of non-empty crops:", len(crop_list))
    print("Number of empty crops:", empty_box)

    # plot histogram of num_cord_list
    import matplotlib.pyplot as plt
    plt.hist(num_cord_list, bins=20)
    plt.xlabel("Number of points in crop")
    plt.ylabel("Frequency")
    plt.title("Histogram of number of points in cropped meshes")
    plt.show()
    # Now save this translation dict as a npy file
    translation_dict_path = os.path.join(cropped_kidney_rendering_save_path, "translation_dict.npy")
    np.save(translation_dict_path, translation_dict)
    print("Saved translation dict to:", translation_dict_path)

if __name__ == "__main__":
    create_kidney_chunks()
    # Now, we can do the surface rendering for these crops.
    # It can be done using our surface Half-surface rendering code.
    cfg = load_config()
    cfg.im_configs.training.num_points_per_axis_sampling = 150
    # Now, we can generate these chunks.
    sr = HalfSurfaceRenderer(cfg=cfg, input_dir=cropped_kidney_graph_save_path,
                             dest_folder=cropped_kidney_rendering_save_path)