#!/usr/bin/env python3
"""ROS 1 adapter for XYZ detections and confirmed tracks."""
import math
from pathlib import Path
import sys

import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker, MarkerArray
from lidar_pkg.msg import Cluster, ClusterArray

# Source checkout (catkin devel) or colocated modules (catkin install).
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here if (here / 'tracking.py').exists() else here.parent))
from tracking import (MultiObjectTracker, PARAM_DEFAULTS, local_to_world,
                      world_to_local, world_velocity_to_local)
from pointcloud import detect


def set_xyz(target, coordinates):
    target.x, target.y, target.z = map(float, coordinates)


class Adapter:
    def __init__(self):
        self.config = {key: rospy.get_param('~' + key, default)
                       for key, default in PARAM_DEFAULTS.items()}
        self.tracker = MultiObjectTracker(self.config)
        self.offset = [self.config['lidar_offset_x'], self.config['lidar_offset_y']]
        self.odom = None
        self.in_world = False
        self.out = rospy.Publisher('/cluster_positions', ClusterArray, queue_size=1)
        self.viz = rospy.Publisher('/lidar_clusters', MarkerArray, queue_size=1)
        self.cloud = rospy.Publisher('/downsampled_points', PointCloud2, queue_size=1)
        if self.config['use_odom_tracking']:
            self.odom_sub = rospy.Subscriber(self.config['odom_topic'], Odometry,
                                             self.on_odom, queue_size=1)
        self.points = rospy.Subscriber(self.config['lidar_topic'], PointCloud2,
                                       self.on_scan, queue_size=1)

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        self.odom = (msg.header.stamp.to_sec(), (p.x, p.y, yaw))

    def on_scan(self, msg):
        stamp = msg.header.stamp.to_sec() or rospy.Time.now().to_sec()
        odom = self.odom
        pose = odom[1] if odom and abs(odom[0] - stamp) <= 0.5 else None
        if self.in_world != (pose is not None):
            self.tracker.reset()
            self.in_world = pose is not None
        xyz = list(pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True))
        filtered, detections = detect(xyz, self.config)
        self.cloud.publish(pc2.create_cloud_xyz32(msg.header, filtered.tolist()))
        if pose:
            for d in detections:
                d['center'] = local_to_world(d['center'], pose, self.offset)
        result = ClusterArray(header=msg.header)
        markers = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
        for t in self.tracker.update(detections, stamp):
            center = world_to_local(t.center, pose, self.offset) if pose else t.center
            velocity = world_velocity_to_local(t.velocity, pose) if pose else t.velocity
            size = np.maximum(t.size, 0.05)
            c = Cluster(id=t.id, age=t.age, point_count=t.point_count,
                        missed_frames=t.missed_frames, confirmed=t.confirmed)
            set_xyz(c.center, center)
            set_xyz(c.size, size)
            set_xyz(c.min_point, center - size/2)
            set_xyz(c.max_point, center + size/2)
            set_xyz(c.velocity, velocity)
            result.clusters.append(c)
            box = Marker(header=msg.header, ns='tracks', id=t.id, type=Marker.CUBE)
            box.pose.position = c.center
            box.pose.orientation.w = 1.0
            box.scale = c.size
            box.color.g, box.color.b, box.color.a = 0.85, 0.7, 0.6
            markers.markers.append(box)
        self.out.publish(result)
        self.viz.publish(markers)


if __name__ == '__main__':
    rospy.init_node('lidar_clustering')
    node = Adapter()
    rospy.spin()
