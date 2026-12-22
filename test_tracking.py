import unittest
import numpy as np
from demo import scene
from pointcloud import detect, components
from tracking import PARAM_DEFAULTS, MultiObjectTracker, local_to_world, world_to_local


def target(x, y):
    return dict(center=np.array([x, y, 0.9]), size=np.ones(3), point_count=20)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = MultiObjectTracker(PARAM_DEFAULTS.copy())

    def test_pipeline(self):
        for i in range(12):
            _, boxes = detect(scene(i))
            self.assertEqual(len(boxes), 2)
            tracks = self.tracker.update(boxes, i * 0.1)
            self.assertEqual(len(tracks), 0 if i < 2 else 2)
            if i == 2:
                upper = max(tracks, key=lambda t: t.center[1]).id
            if i > 2:
                self.assertEqual(max(tracks, key=lambda t: t.center[1]).id, upper)

    def test_identity_and_timeout(self):
        for i in range(10):
            detections = [target(i/10, 1), target(6-i/10, -1)]
            if i % 2:
                detections.reverse()
            tracks = self.tracker.update(detections, i/10)
        left = min(tracks, key=lambda t: t.center[0])
        self.assertGreater(left.velocity[0], 0)
        for i in range(10, 14):
            self.assertEqual(len(self.tracker.update([], i/10)), 2)
        tracks = self.tracker.update([target(1.4, 1)], 1.4)
        self.assertEqual(min(tracks, key=lambda t: t.center[0]).id, left.id)
        self.assertEqual(len(self.tracker.update([target(1.5, 1)], 1.5)), 1)
        for i in range(16, 22):
            tracks = self.tracker.update([], i/10)
        self.assertFalse(tracks)

    def test_empty_or_invalid(self):
        for cloud in ([], [[np.nan, 0, 0], [99, 0, 0]], [[1, 1, 1]]):
            self.assertFalse(detect(cloud)[1])

    def test_transitive_merge(self):
        x = np.array([[0, 0, 0], [.3, 0, 0], [.6, 0, 0], [5, 0, 0]])
        labels = components(x, np.array([1, 2, 3, -1]))
        self.assertEqual(len(set(labels[:3])), 1)
        self.assertEqual(labels[-1], -1)

    def test_transforms(self):
        x = np.array([2.0, -1.0, 1.4])
        for yaw in [0, .3, -1, np.pi]:
            pose, offset = (1, 5, yaw), (.3, -.2)
            world = local_to_world(x, pose, offset)
            np.testing.assert_allclose(world_to_local(world, pose, offset), x)


if __name__ == '__main__':
    unittest.main()
