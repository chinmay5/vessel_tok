from typing import List, Dict, Tuple

import numpy as np
import torch
from pyvista import pyvista_ndarray
from torch import Tensor

def convert_metric_segment_to_inference_format(vtp_filename: str) -> Tuple[List[Dict[str, Tensor]], Tensor]:
    graph, points = build_graph_from_vtp(vtp_filename)
    dfs_edges = dfs_order(graph, points)
    edges_info = []
    for u, v in dfs_edges:
        start = points[u]
        end = points[v]
        distance = np.linalg.norm(end - start)
        if distance < 1e-6:
            # Same point. Artefact of the graph construction.
            continue
        # We need to compute the knn edges for this segment
        # We shall simply return the whole graph info for now
        edges_info.append({
            'start': torch.tensor(start, dtype=torch.float32),
            'end': torch.tensor(end, dtype=torch.float32),
            'distance': torch.tensor(distance, dtype=torch.float32),
        })
    return edges_info, torch.as_tensor(points, dtype=torch.float32)

# New format

import pyvista as pv

def sort_key(p):
    return (round(p[2], 6), round(p[1], 6), round(p[0], 6))


def extract_lines_as_edges(mesh):
    lines = mesh.lines
    n = 0
    edges = []
    while n < len(lines):
        count = lines[n]
        ids = lines[n+1:n+1+count]
        for i in range(count - 1):
            u, v = ids[i], ids[i+1]
            edges.append((u, v))
        n += count + 1
    return edges


def build_graph_from_vtp(vtp_path):
    mesh = pv.read(vtp_path)
    graph = {}
    for u, v in extract_lines_as_edges(mesh):
        graph.setdefault(u, []).append(v)
        graph.setdefault(v, []).append(u)
    return graph, mesh.points


def dfs_order(graph, points):
    visited = set()
    edges = []

    def dfs(u):
        visited.add(u)
        for v in graph[u]:
            if v not in visited:
                if u != v:
                    edges.append((u, v))
                dfs(v)

    sorted_nodes = sorted(graph.keys(), key=lambda idx: sort_key(points[idx]))
    for node in sorted_nodes:
        if node not in visited:
            dfs(node)

    return edges

def knn_neighbors(all_points, query_point, exclude=[], k=5, tol=1e-6):
    tree = KDTree(all_points)
    dists, indices = tree.query([query_point], k=all_points.shape[0])
    indices = indices[0]
    result = []
    for idx in indices:
        if any(np.linalg.norm(all_points[idx] - ex) < tol for ex in exclude):
            continue
        if not any(np.linalg.norm(all_points[idx] - r) < tol for r in result):
            result.append(all_points[idx])
        if len(result) == k:
            break
    return np.array(result)

def prepare_inference_dataset(vtp_path, segments, k=5):
    graph, points = build_graph_from_vtp(vtp_path)
    dfs_edges = dfs_order(graph, points)

    data_samples = []
    for u_idx, v_idx in dfs_edges:
        segment = next(
            (s for s in segments if (
                np.linalg.norm(s["start_node"] - points[u_idx]) < 1e-6 and
                np.linalg.norm(s["end_node"] - points[v_idx]) < 1e-6) or (
                np.linalg.norm(s["start_node"] - points[v_idx]) < 1e-6 and
                np.linalg.norm(s["end_node"] - points[u_idx]) < 1e-6)
            ), None)

        if not segment:
            continue

        start_node = points[u_idx]
        end_node = points[v_idx]
        distance = np.linalg.norm(start_node - end_node)
        residual = np.array(segment["segment_points"])  # Target points

        # KNN conditioning
        exclude = [start_node, end_node]
        knn = knn_neighbors(points, start_node, exclude=exclude, k=k)

        # Autoregressive input: first few past points
        past_points = residual[:5] if len(residual) >= 5 else residual

        data_samples.append({
            "start_node": start_node,
            "end_node": end_node,
            "distance": np.array([distance]),
            "knn_nodes": knn,
            "past_points": past_points,
            "residual": residual
        })

    return data_samples
