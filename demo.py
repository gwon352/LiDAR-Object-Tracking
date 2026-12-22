"""Two synthetic objects over a flat surface. No recording or ROS installation required."""
import numpy as np
from pointcloud import detect
from tracking import MultiObjectTracker, PARAM_DEFAULTS


def scene(frame):
    rng = np.random.default_rng(frame)
    ground = rng.uniform([-10, -4, -0.015], [10, 4, 0.015], size=(700, 3))
    objects = [rng.uniform(-0.22, 0.22, (90, 3)) + np.array([x, y, 1.0])
               for x, y in [(2 + frame * 0.07, 1.5), (7 - frame * 0.06, -1.5)]]
    return np.vstack([ground, *objects])


if __name__ == '__main__':
    tracker = MultiObjectTracker(PARAM_DEFAULTS.copy())
    for i in range(12):
        _, objects = detect(scene(i))
        tracks = tracker.update(objects, i * 0.1)
        print(f'frame {i:02d}   detections {len(objects)}   confirmed IDs {[t.id for t in tracks]}')
