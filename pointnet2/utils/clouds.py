"""Point-cloud helpers: indexing photo/scan pairs, cleaning, normals and curvature, simulated paper."""
import os
import re

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

_NAME = re.compile(r"^Raw_([^_]+)_([^_]+)_(.+)_(color\.png|points\.npy)$")


def find_pairs(root):
    """Photo/scan pairs under ``root``: a list of dicts (person, time, photo, scan), sorted by person and time.

    Files are named ``Raw_{image}_{person}_{time}_color.png`` and ``..._points.npy``.
    """
    found = {}
    for folder, _, names in os.walk(root):
        for name in names:
            m = _NAME.match(name)
            if m:
                entry = found.setdefault((m[2], m[3], m[1]), dict(person=m[2], time=m[3]))
                entry["photo" if m[4] == "color.png" else "scan"] = os.path.join(folder, name)
    return [found[key] for key in sorted(found) if len(found[key]) == 4]


def _local_planes(xyz, k):
    """For each point: mean, eigenvalues (ascending) and unit normal of its k nearest neighbours."""
    _, near = cKDTree(xyz).query(xyz, k=min(k, len(xyz)))
    mean = xyz[near].mean(axis=1)
    d = xyz[near] - mean[:, None]
    values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", d, d) / near.shape[1])
    return mean, values, vectors[:, :, 0]


def clean_cloud(xyz):
    """Remove isolated points, floating fragments and spikes, then smooth lightly."""
    # isolated points: unusually far from their 8 nearest neighbours
    distance = cKDTree(xyz).query(xyz, k=9)[0][:, 1:].mean(axis=1)
    xyz = xyz[distance <= distance.mean() + 3 * distance.std()]
    # fragments: keep only the largest connected piece
    tree = cKDTree(xyz)
    spacing = np.median(tree.query(xyz, k=2)[0][:, 1])
    pairs = tree.query_pairs(4 * spacing, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xyz), len(xyz)))
    piece = connected_components(graph, directed=False)[1]
    xyz = xyz[piece == np.bincount(piece).argmax()]
    # spikes: more than 3 robust standard deviations off the local surface
    mean, _, normal = _local_planes(xyz, 16)
    off = np.abs(((xyz - mean) * normal).sum(axis=1))
    xyz = xyz[off <= 3 * 1.4826 * np.median(off) + 1e-12]
    # smoothing: move every point halfway onto its local surface
    mean, _, normal = _local_planes(xyz, 10)
    return xyz - 0.5 * ((xyz - mean) * normal).sum(axis=1, keepdims=True) * normal


def normals_and_curvature(xyz, k=20):
    """Unit normals facing the viewer (+z) and curvature l0 / (l0 + l1 + l2) from k neighbours."""
    _, values, normal = _local_planes(xyz, k)
    normal = np.where(normal[:, 2:] < 0, -normal, normal)
    return normal, values[:, 0] / np.maximum(values.sum(axis=1), 1e-12)


def to_unit_sphere(xyz):
    """Centre the points and scale them so the furthest one is at distance 1."""
    xyz = xyz - xyz.mean(axis=0)
    return xyz / np.linalg.norm(xyz, axis=1).max()


def paper_sheet(n, bend, rng):
    """xyz of a face-sized sheet of paper as a depth camera sees it (bend = 0 is flat)."""
    xy = rng.uniform(-1, 1, (4 * n, 2))
    xy = xy[(xy[:, 0] / 0.65) ** 2 + xy[:, 1] ** 2 <= 1][:n]
    return np.column_stack([xy, -bend * xy[:, 0] ** 2 + rng.normal(0, 0.004, len(xy))])
