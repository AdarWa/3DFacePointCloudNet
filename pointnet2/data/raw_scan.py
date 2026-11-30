"""Turn raw depth-camera point clouds into the ``[N, 7]`` format the network expects.

Raw files are named ``Raw_{image_id}_{subject_id}_{timestamp}_points.npy`` with a
matching ``..._color.png``. A points file may be

* organized: ``[H, W, 3+]``, one 3D point per pixel;
* flat and organized: ``[H * W, 3+]`` where H, W is the colour image size;
* unorganized: ``[N, 3+]``.

Only the first three columns (x, y, z) are used. Invalid points (NaN / inf / all
zero) are dropped. Two kinds of input are handled by ``raw_to_cloud``:

* **camera clouds** (the scene as the depth camera saw it, camera at the origin):
  1. crop the face: if the points are organized and a 2D face box is given (from
     the colour image), keep the points inside the box; then keep the points
     within ``face_radius_mm`` of the nose tip (the valid point closest to the
     camera);
  2. remove isolated outlier points;
  3. estimate normals (oriented towards the camera) and PCL-style curvature;
  4. rotate from camera coordinates into the face frame (nose towards +z, y up);
* **pre-cropped clouds** (already just the face, centred on the origin): normals
  (oriented towards +z) and curvature only; the axes are kept as they are, so the
  orientation has to be checked separately (see ``ORIENTATIONS``).

Both then get centred, scaled into the unit sphere and sampled to ``num_points``.
"""
from __future__ import absolute_import, division, print_function

import os
import re
import zlib
from collections import defaultdict

import numpy as np

RAW_NAME = re.compile(r"^Raw_(?P<image_id>[^_]+)_(?P<subject>[^_]+)_(?P<timestamp>.+)_"
                      r"(?P<kind>color\.png|points\.npy)$")

# Camera conventions -> rotation into the face frame (x right, y up, nose towards +z).
CAMERA_TO_FACE = {
    "opencv": np.diag([1.0, -1.0, -1.0]),   # x right, y down, z forward (RealSense, Kinect, OpenCV)
    "opengl": np.eye(3),                    # x right, y up, z towards the viewer
}

# Candidate orientations for pre-cropped clouds whose axes are unknown: the four
# 180-degree turns. The right one makes the face look like the training data.
ORIENTATIONS = {
    "as stored": np.diag([1.0, 1.0, 1.0]),
    "turned about x": np.diag([1.0, -1.0, -1.0]),
    "turned about y": np.diag([-1.0, 1.0, -1.0]),
    "turned about z": np.diag([-1.0, -1.0, 1.0]),
}


def orient_cloud(cloud, rotation):
    """Apply a rotation to an ``[N, 7]`` cloud (array or tensor); normals keep pointing to +z."""
    rot = np.asarray(rotation, dtype=np.float32)
    out = cloud.copy() if isinstance(cloud, np.ndarray) else cloud.clone()
    r = rot if isinstance(cloud, np.ndarray) else out.new_tensor(rot)
    out[:, 0:3] = cloud[:, 0:3] @ r.T
    out[:, 3:6] = cloud[:, 3:6] @ r.T * (1.0 if rot[2, 2] > 0 else -1.0)
    return out


def face_profile(xyz, bins=20):
    """Up/down-sensitive signature of a unit-sphere face: width and forward-most depth per
    height band (bottom to top). Comparing it with a reference dataset's median profile tells
    which of ``ORIENTATIONS`` turns a cloud upright."""
    band = np.clip(np.digitize(xyz[:, 1], np.linspace(-1, 1, bins + 1)) - 1, 0, bins - 1)
    width = np.array([np.ptp(xyz[band == b, 0]) if (band == b).sum() > 5 else 0.0 for b in range(bins)])
    front = np.array([xyz[band == b, 2].max() if (band == b).sum() > 5 else xyz[:, 2].min() for b in range(bins)])
    return np.concatenate([width, front])


def looks_precropped(xyz):
    """True if the cloud is centred on the origin, i.e. already cropped and normalised.

    A camera cloud is never centred on the origin: the camera sits there and the
    scene lies in front of it.
    """
    centre = xyz.mean(axis=0)
    return np.linalg.norm(centre) < 0.25 * np.linalg.norm(xyz - centre, axis=1).max()


# ---------------------------------------------------------------------------
# Dataset index
# ---------------------------------------------------------------------------
def parse_raw_name(path):
    """``{"image_id", "subject", "timestamp", "kind"}`` for a raw file name, else None."""
    m = RAW_NAME.match(os.path.basename(path))
    return m.groupdict() if m else None


def find_raw_pairs(root):
    """Index colour/points pairs under ``root`` (searched recursively).

    Returns ``(pairs, unpaired)``: ``pairs`` is a list of dicts with keys ``key``,
    ``image_id``, ``subject``, ``timestamp``, ``color`` and ``points``, sorted by
    subject then timestamp; ``unpaired`` lists files without their partner.
    """
    found = defaultdict(dict)
    for dirpath, _, fnames in os.walk(os.path.expanduser(root)):
        for fname in fnames:
            info = parse_raw_name(fname)
            if info is None:
                continue
            key = "Raw_{image_id}_{subject}_{timestamp}".format(**info)
            entry = found[key]
            entry.update(key=key, image_id=info["image_id"], subject=info["subject"],
                         timestamp=info["timestamp"])
            entry["color" if info["kind"] == "color.png" else "points"] = os.path.join(dirpath, fname)
    pairs = [e for e in found.values() if "color" in e and "points" in e]
    unpaired = [e.get("color", e.get("points")) for e in found.values()
                if not ("color" in e and "points" in e)]
    pairs.sort(key=lambda e: (e["subject"], e["timestamp"], e["image_id"]))
    return pairs, sorted(unpaired)


# ---------------------------------------------------------------------------
# Loading and cropping
# ---------------------------------------------------------------------------
def load_raw_points(path, image_size=None):
    """Valid xyz points of a raw scan, plus their pixel coordinates when organized.

    ``image_size`` is the colour image's ``(width, height)``; a flat array with
    exactly width * height rows is treated as organized at that size.
    Returns ``(xyz [M, 3] float64, pixels [M, 2] (col, row) or None, grid (W, H) or None)``.
    """
    a = np.load(path, allow_pickle=False)
    grid = None
    if a.ndim == 3 and a.shape[2] >= 3:
        h, w = a.shape[:2]
        a = a.reshape(-1, a.shape[2])
        grid = (w, h)
    elif a.ndim == 2 and a.shape[1] >= 3:
        if image_size is not None and len(a) == image_size[0] * image_size[1]:
            grid = tuple(image_size)
    else:
        raise ValueError("unsupported points array shape {}".format(a.shape))
    xyz = a[:, :3].astype(np.float64)
    valid = np.isfinite(xyz).all(axis=1) & (np.abs(xyz).sum(axis=1) > 0)
    pixels = None
    if grid is not None:
        idx = np.arange(len(xyz))
        pixels = np.stack([idx % grid[0], idx // grid[0]], axis=1)[valid]
    return xyz[valid], pixels, grid


def to_metres(xyz):
    """Scale factor that converts the cloud to metres (raw clouds come in m or mm)."""
    return 0.001 if np.median(np.linalg.norm(xyz, axis=1)) > 20 else 1.0


def remove_outliers(xyz, k=8, std_ratio=2.0):
    """Statistical outlier removal: drop points whose mean neighbour distance is unusually large."""
    from scipy.spatial import cKDTree
    if len(xyz) <= k:
        return xyz
    d, _ = cKDTree(xyz).query(xyz, k=k + 1)
    mean_d = d[:, 1:].mean(axis=1)
    return xyz[mean_d <= mean_d.mean() + std_ratio * mean_d.std()]


def crop_face(xyz, pixels=None, box=None, image_size=None, grid=None, face_radius_mm=95.0,
              box_margin=0.15):
    """Face points (metres, camera coordinates) and the nose tip.

    With organized points and a face ``box`` (x1, y1, x2, y2 in colour-image pixels)
    only points inside the (enlarged) box are considered. The nose tip is the point
    closest to the camera after outlier removal; the face is everything within
    ``face_radius_mm`` of it.
    """
    xyz = xyz * to_metres(xyz)
    if box is not None and pixels is not None:
        sx = grid[0] / float(image_size[0]) if image_size else 1.0
        sy = grid[1] / float(image_size[1]) if image_size else 1.0
        x1, y1, x2, y2 = box
        mx, my = (x2 - x1) * box_margin, (y2 - y1) * box_margin
        inside = ((pixels[:, 0] >= (x1 - mx) * sx) & (pixels[:, 0] <= (x2 + mx) * sx) &
                  (pixels[:, 1] >= (y1 - my) * sy) & (pixels[:, 1] <= (y2 + my) * sy))
        xyz = xyz[inside]
    if len(xyz) < 100:
        raise ValueError("too few valid points near the face ({})".format(len(xyz)))
    clean = remove_outliers(xyz)
    nose = clean[np.argmin(np.linalg.norm(clean, axis=1))]   # closest point to the camera
    face = clean[np.linalg.norm(clean - nose, axis=1) <= face_radius_mm / 1000.0]
    return face, nose


# Cleaning defaults (see ``clean_cloud``); spacing-relative, so they work in any unit.
DEFAULT_CLEAN = dict(
    outlier_k=8, outlier_std=3.0,   # statistical outliers: mean distance to 8 neighbours > mean + 3 std
    component_radius=4.0,           # keep the largest piece connected at 4 x the median point spacing
    spike_k=16, spike_sigma=3.0,    # spikes: further than 3 robust std from the local plane of 16 neighbours
    smooth_iterations=1,            # passes moving each point towards its local plane (0 = off)
    smooth_k=10, smooth_step=0.5)   # neighbours per plane; fraction of the distance moved (gentle)


def local_planes(xyz, k):
    """Neighbour means and unit normals of the plane fitted to each point's k neighbours."""
    from scipy.spatial import cKDTree
    _, nbrs = cKDTree(xyz).query(xyz, k=min(k, len(xyz)))
    mean = xyz[nbrs].mean(axis=1)
    pts = xyz[nbrs] - mean[:, None]
    _, evecs = np.linalg.eigh(np.einsum("nki,nkj->nij", pts, pts))
    return mean, evecs[:, :, 0]


def clean_cloud(xyz, outlier_k=8, outlier_std=2.0, component_radius=4.0, spike_k=16, spike_sigma=3.0,
                smooth_iterations=1, smooth_k=10, smooth_step=0.5):
    """Remove outliers, floating fragments and spikes, then lightly smooth.

    Returns ``(clean xyz, report)`` where ``report`` counts the points removed by
    each step. Steps:

    1. statistical outliers (``remove_outliers``);
    2. everything but the largest connected piece, with points linked when closer
       than ``component_radius`` x the median point spacing (hair, shoulders,
       floating noise);
    3. spikes: points further from the plane fitted to their ``spike_k``
       neighbours than ``spike_sigma`` robust standard deviations;
    4. ``smooth_iterations`` passes moving each point ``smooth_step`` of the way onto
       the plane of its ``smooth_k`` neighbours, which reduces sensor noise in depth
       while keeping the face shape.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    report = {}
    n = len(xyz)
    xyz = remove_outliers(xyz, outlier_k, outlier_std)
    report["outliers"] = n - len(xyz)

    n = len(xyz)
    d, _ = cKDTree(xyz).query(xyz, k=2)
    spacing = np.median(d[:, 1])
    pairs = cKDTree(xyz).query_pairs(component_radius * spacing, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    xyz = xyz[label == np.argmax(np.bincount(label))]
    report["fragments"] = n - len(xyz)

    n = len(xyz)
    mean, normal = local_planes(xyz, spike_k)
    residual = ((xyz - mean) * normal).sum(axis=1)
    sigma = 1.4826 * np.median(np.abs(residual)) + 1e-12
    xyz = xyz[np.abs(residual) <= spike_sigma * sigma]
    report["spikes"] = n - len(xyz)

    for _ in range(smooth_iterations):
        mean, normal = local_planes(xyz, smooth_k)
        xyz = xyz - smooth_step * ((xyz - mean) * normal).sum(axis=1, keepdims=True) * normal
    return xyz, report


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def normals_curvature(xyz, k=20, viewpoint=(0.0, 0.0, 0.0)):
    """Normals (oriented towards ``viewpoint``) and curvature l0/(l0+l1+l2) from k neighbours."""
    from scipy.spatial import cKDTree
    k = min(k, len(xyz))
    _, nbrs = cKDTree(xyz).query(xyz, k=k)
    pts = xyz[nbrs] - xyz[nbrs].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", pts, pts) / k
    evals, evecs = np.linalg.eigh(cov)                   # ascending eigenvalues
    normals = evecs[:, :, 0]
    flip = ((np.asarray(viewpoint) - xyz) * normals).sum(axis=1) < 0
    normals[flip] *= -1
    curvature = evals[:, 0] / np.maximum(evals.sum(axis=1), 1e-12)
    return normals, curvature


def raw_to_cloud(points_path, image_size=None, box=None, num_points=2048, face_radius_mm=95.0,
                 curvature_k=20, camera="opencv", crop="auto", clean=None, rotation=None, seed=None):
    """Full preprocessing of one scan -> float32 ``[num_points, 7]``. Raises ValueError on failure.

    ``crop``: "camera" (crop the face out of a camera cloud), "none" (the cloud is
    already the face) or "auto" (decide with ``looks_precropped``).
    ``clean``: None, or keyword arguments for ``clean_cloud`` (e.g. ``DEFAULT_CLEAN``),
    applied before normals and curvature are computed.
    ``rotation``: optional 3x3 rotation applied at the end (e.g. one of ``ORIENTATIONS``
    to turn pre-cropped faces upright); normals keep pointing towards +z.
    """
    xyz, pixels, grid = load_raw_points(points_path, image_size)
    if crop == "auto":
        crop = "none" if looks_precropped(xyz) else "camera"
    if crop == "camera":
        face, _ = crop_face(xyz, pixels, box, image_size, grid, face_radius_mm)
        if clean is not None:
            face, _ = clean_cloud(face, **clean)
        if len(face) < num_points // 2:
            raise ValueError("face crop has only {} points (< {})".format(len(face), num_points // 2))
        normals, curvature = normals_curvature(face, curvature_k)   # camera at the origin
        rot = CAMERA_TO_FACE[camera]
        face, normals = face @ rot.T, normals @ rot.T
    else:
        face = clean_cloud(xyz, **clean)[0] if clean is not None else remove_outliers(xyz)
        if len(face) < num_points // 2:
            raise ValueError("cloud has only {} valid points (< {})".format(len(face), num_points // 2))
        far = face.mean(axis=0) + np.array([0.0, 0.0, 1e3]) * np.ptp(face, axis=0).max()
        normals, curvature = normals_curvature(face, curvature_k, viewpoint=far)   # towards +z
    if rotation is not None:
        rot = np.asarray(rotation, dtype=np.float64)
        face, normals = face @ rot.T, normals @ rot.T * (1.0 if rot[2, 2] > 0 else -1.0)
    face = face - face.mean(axis=0)
    face = face / np.linalg.norm(face, axis=1).max()
    if seed is None:
        seed = zlib.crc32(os.path.basename(points_path).encode())
    rng = np.random.RandomState(seed)
    choice = rng.choice(len(face), num_points, replace=len(face) < num_points)
    cloud = np.concatenate([face, normals, curvature[:, None]], axis=1)[choice]
    return cloud.astype(np.float32)
