"""Constant-velocity tracks over 3-D LiDAR detections."""
import numpy as np
from scipy.optimize import linear_sum_assignment


PARAM_DEFAULTS = {
    "ransac_threshold": 0.4,
    "min_cluster_size": 5,
    "min_samples": 3,
    "cluster_selection_epsilon": 0.20,
    "lidar_topic": "/velodyne_points",
    "roi_x_min": -15.0,
    "roi_x_max": 15.0,
    "roi_y_min": -6.0,
    "roi_y_max": 6.0,
    "roi_z_min": -5.0,
    "roi_z_max": 5.0,
    "association_distance": 1.5,
    "size_cost_weight": 0.25,
    "min_confirmed_hits": 3,
    "max_missed_frames": 5,
    "process_noise": 2.0,
    "measurement_noise": 0.20,
    "tracking_nominal_dt": 0.10,
    "tracking_max_dt": 0.50,
    "use_odom_tracking": True,
    "odom_topic": "/odom",
    "lidar_offset_x": 0.0,
    "lidar_offset_y": 0.0,
}

class KalmanTrack:
    """Constant-velocity Kalman track for one LiDAR obstacle."""

    def __init__(self, track_id, detection, config):
        center = detection["center"]
        self.id = track_id
        self.state = np.array([center[0], center[1], 0.0, 0.0], dtype=float)
        self.covariance = np.diag([0.5, 0.5, 10.0, 10.0]).astype(float)
        self.z = float(center[2])
        self.size = detection["size"].astype(float).copy()
        self.point_count = int(detection["point_count"])
        self.hits = 1
        self.consecutive_hits = 1
        self.age = 1
        self.missed_frames = 0
        self.confirmed = config["min_confirmed_hits"] <= 1
        self.updated_this_frame = True
        self.config = config

    def predict(self, dt):
        dt2 = dt * dt
        transition = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        acceleration_model = np.array([
            [0.5 * dt2, 0.0],
            [0.0, 0.5 * dt2],
            [dt, 0.0],
            [0.0, dt],
        ])
        process_covariance = (
            acceleration_model
            @ acceleration_model.T
            * self.config["process_noise"]
        )

        self.state = transition @ self.state
        self.covariance = (
            transition @ self.covariance @ transition.T + process_covariance
        )
        self.age += 1
        self.updated_this_frame = False

    def update(self, detection):
        observation = np.array(detection["center"][:2], dtype=float)
        observation_model = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ])
        measurement_covariance = np.eye(2) * self.config["measurement_noise"] ** 2
        innovation = observation - observation_model @ self.state
        innovation_covariance = (
            observation_model
            @ self.covariance
            @ observation_model.T
            + measurement_covariance
        )
        kalman_gain = (
            self.covariance
            @ observation_model.T
            @ np.linalg.inv(innovation_covariance)
        )

        self.state = self.state + kalman_gain @ innovation
        identity = np.eye(4)
        self.covariance = (
            identity - kalman_gain @ observation_model
        ) @ self.covariance

        # Z and box size do not need a motion model; exponential smoothing is
        # enough to prevent a noisy box from flickering in RViz.
        smoothing = 0.35
        self.z = (1.0 - smoothing) * self.z + smoothing * detection["center"][2]
        self.size = (1.0 - smoothing) * self.size + smoothing * detection["size"]
        self.point_count = int(detection["point_count"])
        self.hits += 1
        self.consecutive_hits += 1
        self.missed_frames = 0
        self.updated_this_frame = True
        if self.consecutive_hits >= self.config["min_confirmed_hits"]:
            self.confirmed = True

    def mark_missed(self):
        self.missed_frames += 1
        self.consecutive_hits = 0

    @property
    def center(self):
        return np.array([self.state[0], self.state[1], self.z], dtype=float)

    @property
    def velocity(self):
        return np.array([self.state[2], self.state[3], 0.0], dtype=float)


class MultiObjectTracker:
    """Associates cluster detections and preserves their IDs over time."""

    def __init__(self, config):
        self.config = config
        self.tracks = []
        self.next_track_id = 0
        self.last_stamp = None

    def reset(self):
        self.tracks = []
        self.last_stamp = None

    def _calculate_dt(self, stamp):
        stamp_sec = float(stamp)
        if not np.isfinite(stamp_sec):
            raise ValueError("Expected a finite timestamp in seconds")

        if self.last_stamp is None:
            dt = self.config["tracking_nominal_dt"]
        else:
            dt = stamp_sec - self.last_stamp
            if dt <= 0.0:
                dt = self.config["tracking_nominal_dt"]
            dt = min(dt, self.config["tracking_max_dt"])

        self.last_stamp = stamp_sec
        return max(dt, 0.001)

    def _associate(self, detections):
        if not self.tracks or not detections:
            return [], set(range(len(self.tracks))), set(range(len(detections)))

        cost_matrix = np.full((len(self.tracks), len(detections)), 1.0e6)
        position_distances = np.full_like(cost_matrix, 1.0e6)

        for track_idx, current_track in enumerate(self.tracks):
            for detection_idx, detection in enumerate(detections):
                position_distance = np.linalg.norm(
                    current_track.center[:2] - detection["center"][:2]
                )
                position_distances[track_idx, detection_idx] = position_distance
                if position_distance <= self.config["association_distance"]:
                    size_distance = np.linalg.norm(
                        current_track.size[:2] - detection["size"][:2]
                    )
                    cost_matrix[track_idx, detection_idx] = (
                        position_distance
                        + self.config["size_cost_weight"] * size_distance
                    )

        row_indices, column_indices = linear_sum_assignment(cost_matrix)
        matches = []
        unmatched_tracks = set(range(len(self.tracks)))
        unmatched_detections = set(range(len(detections)))

        for track_idx, detection_idx in zip(row_indices, column_indices):
            if position_distances[track_idx, detection_idx] > self.config["association_distance"]:
                continue
            matches.append((track_idx, detection_idx))
            unmatched_tracks.discard(track_idx)
            unmatched_detections.discard(detection_idx)

        return matches, unmatched_tracks, unmatched_detections

    def update(self, detections, stamp):
        dt = self._calculate_dt(stamp)
        for current_track in self.tracks:
            current_track.predict(dt)

        matches, unmatched_tracks, unmatched_detections = self._associate(detections)

        for track_idx, detection_idx in matches:
            self.tracks[track_idx].update(detections[detection_idx])

        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()

        for detection_idx in unmatched_detections:
            self.tracks.append(KalmanTrack(
                self.next_track_id,
                detections[detection_idx],
                self.config,
            ))
            self.next_track_id += 1

        self.tracks = [
            current_track for current_track in self.tracks
            if current_track.missed_frames <= self.config["max_missed_frames"]
        ]
        return [current_track for current_track in self.tracks if current_track.confirmed]


def local_to_world(vector, ego_pose, lidar_offset):
    """Transform a LiDAR-frame position into the odometry frame."""
    ego_x, ego_y, ego_yaw = ego_pose
    local_x = vector[0] + lidar_offset[0]
    local_y = vector[1] + lidar_offset[1]
    cos_yaw = np.cos(ego_yaw)
    sin_yaw = np.sin(ego_yaw)
    return np.array([
        ego_x + cos_yaw * local_x - sin_yaw * local_y,
        ego_y + sin_yaw * local_x + cos_yaw * local_y,
        vector[2],
    ])


def world_to_local(vector, ego_pose, lidar_offset):
    """Transform an odometry-frame position into the LiDAR frame."""
    ego_x, ego_y, ego_yaw = ego_pose
    delta_x = vector[0] - ego_x
    delta_y = vector[1] - ego_y
    cos_yaw = np.cos(ego_yaw)
    sin_yaw = np.sin(ego_yaw)
    return np.array([
        cos_yaw * delta_x + sin_yaw * delta_y - lidar_offset[0],
        -sin_yaw * delta_x + cos_yaw * delta_y - lidar_offset[1],
        vector[2],
    ])


def world_velocity_to_local(vector, ego_pose):
    """Rotate an odometry-frame velocity into the LiDAR frame."""
    ego_yaw = ego_pose[2]
    cos_yaw = np.cos(ego_yaw)
    sin_yaw = np.sin(ego_yaw)
    return np.array([
        cos_yaw * vector[0] + sin_yaw * vector[1],
        -sin_yaw * vector[0] + cos_yaw * vector[1],
        vector[2],
    ])
