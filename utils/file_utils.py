import pickle

import numpy as np
import pyvista as pv


def load_vtp(filename):
    """
    Loads a VTP file using pyvista and returns the mesh.
    """
    mesh = pv.read(filename)
    # Zero-COM subspace
    mesh.points -= np.mean(mesh.points, axis=0)
    return mesh


def save_pickle(arr, filename):
    with open(filename, 'wb') as file:
        pickle.dump(arr, file)


def load_pickle(filename):
    with open(filename, 'rb') as file:
        arr = pickle.load(file)
    return arr


def save_segment(mesh, segment, output_filename):
    """
    Saves a segment (list of point indices) to a VTP file using pyvista.
    The segment is saved as a polyline.
    """
    # Extract the points for this segment.
    pts = mesh.points[segment]
    # Create the polyline connectivity.
    # Format: [n, 0, 1, 2, ..., n-1] where n is the number of points.
    n = len(segment)
    polyline = np.hstack(([n], np.arange(n)))
    segment_mesh = pv.PolyData(pts, lines=polyline)
    segment_mesh.save(output_filename)
