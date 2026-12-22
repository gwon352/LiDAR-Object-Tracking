"""Point-cloud processing shared by the synthetic demo and the ROS adapter."""
import hdbscan
import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import RANSACRegressor

from tracking import PARAM_DEFAULTS


def components(points, labels, radius=0.5):
    """Combine neighboring fragment centers, excluding HDBSCAN noise."""
    keys = np.unique(labels[labels >= 0])
    if len(keys) < 2:
        return labels
    centers = np.stack([points[labels == key, :2].mean(axis=0) for key in keys])
    parent = list(range(len(keys)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, j in cKDTree(centers).query_pairs(radius):
        parent[root(j)] = root(i)
    merged = labels.copy()
    for i, key in enumerate(keys):
        merged[labels == key] = keys[root(i)]
    return merged


def detect(xyz, config=PARAM_DEFAULTS):
    """Return filtered XYZ and axis-aligned detections in metres."""
    pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
    low, high = (np.array([config[f'roi_{a}_{s}'] for a in 'xyz'])
                 for s in ('min', 'max'))
    pts = pts[np.all(np.isfinite(pts) & (pts >= low) & (pts <= high), axis=1)]
    if len(pts) < 3:
        return pts, []
    indices = np.unique(np.floor(pts / 0.05), axis=0, return_index=True)[1]
    pts = pts[indices]
    minimum = max(config['min_cluster_size'], config['min_samples'] + 1, 3)
    if len(pts) < minimum:
        return pts, []
    fit = RANSACRegressor(residual_threshold=config['ransac_threshold'], random_state=0)
    try:
        fit.fit(pts[:, :2], pts[:, 2])
    except ValueError:
        return pts, []
    pts = pts[~fit.inlier_mask_]
    if len(pts) < minimum:
        return pts, []
    model = hdbscan.HDBSCAN(min_samples=config['min_samples'],
                            min_cluster_size=config['min_cluster_size'],
                            cluster_selection_epsilon=config['cluster_selection_epsilon'])
    groups = components(pts, model.fit_predict(pts))
    found = []
    for key in np.unique(groups[groups >= 0]):
        cloud = pts[groups == key]
        bottom, top = cloud.min(axis=0), cloud.max(axis=0)
        size = top - bottom
        if size[0] < 5.0 and size[1] < 2.5:
            found.append(dict(center=(top + bottom) / 2, size=size, point_count=len(cloud)))
    return pts, found
