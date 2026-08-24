import re

import os
import glob
import pyvista as pv
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm


def read_vtp_to_graph(path):
    """
    Load a .vtp file as a NetworkX graph:
    - points become nodes
    - line cells of 2 points become edges
    """
    mesh = pv.read(path)
    G = nx.Graph()
    # add nodes
    for i, pt in enumerate(mesh.points):
        G.add_node(i)
    # add edges from lines
    lines = mesh.lines.reshape(-1, 3)
    for count, u, v in lines:
        if count == 2:
            G.add_edge(int(u), int(v))
    return G

def compute_graph_stats(G):
    """
    Compute the three requested properties:
      - nodes:      number of nodes
      - edges:      number of edges
      - avg_degree: average node degree
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n > 0:
        avg_deg = sum(d for _, d in G.degree()) / n
    else:
        avg_deg = 0.0
    return {
        'nodes': n,
        'edges': m,
        'avg_degree': avg_deg
    }

def aggregate_folder(folder_path):
    """
    For each .vtp in folder_path, compute graph stats.
    Returns a DataFrame with one row per file.
    """
    records = []
    for fn in glob.glob(os.path.join(folder_path, '*graph.vtp')):
        G = read_vtp_to_graph(fn)
        stats = compute_graph_stats(G)
        stats['file'] = os.path.basename(fn)
        records.append(stats)
    df = pd.DataFrame(records)
    return df


def get_dataset_name(path) -> str:
    # /mnt/elephant/supro/dataset/all_graph_data/AeroPath/voreen/voreen_output
    match = re.search(r'(?<=/all_graph_data/)[^/]+', path)
    extra_string = ""
    if "artery" in path:
        extra_string = "_artery"
    if "vein" in path:
        extra_string = "_vein"
    if match:
        return f"{match.group(0)}{extra_string}"
    raise ValueError(f"Could not extract dataset name from path: {path}")


def compute_summary(folders):
    """
    Given a list of folders, returns:
      dfs      = { folder_path: per-file DataFrame }
      mean_df  = DataFrame of shape (n_folders, 3 features)
      std_df   = same shape, with standard deviations
    """
    dfs = {}
    folder_names = []
    means = []
    stds = []

    for folder in folders:
        df = aggregate_folder(folder)
        dfs[get_dataset_name(folder)] = df
        folder_names.append(get_dataset_name(folder))
        stats_df = df[['nodes','edges','avg_degree']]
        means.append(stats_df.mean())
        stds.append(stats_df.std())

    mean_df = pd.DataFrame(means, index=folder_names)
    std_df  = pd.DataFrame(stds,  index=folder_names)
    return dfs, mean_df, std_df

def plot_grouped_bar(mean_df, std_df, output_path=None):
    """
    Grouped bar chart:
      - x-axis = folders (len = n_folders)
      - one bar per feature at each folder
    """
    folders  = mean_df.index.tolist()     # e.g. 10 folders
    features = mean_df.columns.tolist()   # ['nodes','edges','avg_degree']
    n_folders = len(folders)
    n_feat    = len(features)

    # 1) base positions for each folder
    x = np.arange(n_folders)

    # 2) each bar-group width and individual bar width
    total_width = 0.8
    bar_width   = total_width / n_feat

    fig, ax = plt.subplots(figsize=(max(8, n_folders), 5))

    # 3) for each feature, plot one series of n_folders bars
    for j, feature in enumerate(features):
        heights  = mean_df[feature].to_numpy()    # shape (n_folders,)
        errors   = std_df[feature].to_numpy()     # shape (n_folders,)
        positions = x + j * bar_width             # shape (n_folders,)

        ax.bar(
            positions,
            heights,
            bar_width,
            yerr=errors,
            capsize=3,
            label=feature
        )

    # 4) center the x-ticks under the groups
    ax.set_xticks(x + total_width/2 - bar_width/2)
    ax.set_xticklabels(folders, rotation=45, ha='right')

    ax.set_xlabel("Folder")
    ax.set_ylabel("Value")
    ax.set_title("Comparison of Graph Properties Across Folders")
    ax.legend(title="Feature", bbox_to_anchor=(1.05,1), loc="upper left")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
    else:
        plt.show()


def plot_combined_boxplots(dict_of_dfs, output_path=None):
    """
    Given a dict mapping dataset labels -> DataFrames (with 3 numeric columns),
    produce a single figure with three boxplot subplots side by side.
    Uses matplotlib's boxplot to avoid pandas dtype issues.

    dict_of_dfs: Dict[str, pd.DataFrame]
        Each DataFrame must have the same three numeric columns (e.g. ['nodes','edges','avg_degree'])
    output_path: Optional[str]
        If provided, saves the combined figure to this path; otherwise, shows it interactively.
    """
    # Extract property names
    props = list(next(iter(dict_of_dfs.values())).select_dtypes(include='number').columns)
    n_props = len(props)

    # Prepare data lists and labels
    labels = list(dict_of_dfs.keys())  # dataset names
    data = {prop: [df[prop].values for df in dict_of_dfs.values()] for prop in props}

    # Create figure and subplots
    fig, axes = plt.subplots(1, n_props, figsize=(5 * n_props, 6), constrained_layout=True)

    # Plot each property's boxplot
    for ax, prop in zip(axes, props):
        ax.boxplot(data[prop], labels=labels)
        ax.set_title(f'Boxplot of {prop}')
        ax.set_ylabel(prop)
        ax.set_xlabel('Dataset')
        ax.tick_params(axis='x', rotation=45)

    # Save or show
    if output_path:
        fig.savefig(output_path)
    else:
        plt.show()


def main(output_dir=None):
    """
    output_dir: optional directory to save plots
    """
    # Detect folders
    folders = [
        '/mnt/elephant/supro/dataset/all_graph_data/AeroPath/voreen/voreen_output',
        '/mnt/elephant/supro/dataset/all_graph_data/AIIB2023/voreen/voreen_output',
        '/mnt/elephant/supro/dataset/all_graph_data/ATM2022/voreen/voreen_output',
        '/mnt/elephant/supro/dataset/all_graph_data/LOLA2011/voreen/voreen_output',
        '/mnt/elephant/supro/dataset/all_graph_data/COSTA/voreen/voreen_output',
        '/mnt/elephant/supro/dataset/all_graph_data/Pulmonary_AV/artery/voreen/voreen_output',
        '/mnt/elephant/supro/dataset/all_graph_data/Pulmonary_AV/vein/voreen/voreen_output',
        '/mnt/elephant/supro/dataset/all_graph_data/PARSE2022/train/voreen/voreen_output',
        '/mnt/elephant/supro/dataset/all_graph_data/HiPaS/annotation/artery/voreen/voreen_output',
        '/mnt/elephant/supro/dataset/all_graph_data/HiPaS/annotation/vein/voreen/voreen_output',
    ]

    # compute per-file and per-folder stats
    dfs, mean_df, std_df = compute_summary(folders)
    plot_combined_boxplots(dfs, output_path=None)
    plot_grouped_bar(mean_df, std_df, output_path=output_dir)


if __name__ == '__main__':
    output_dir = None
    main(output_dir=output_dir)
