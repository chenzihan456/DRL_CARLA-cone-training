"""Offline checks for geometry, sensor projection and the actual MPC QP."""
import unittest
import numpy as np
from cone_racing.tracks.cone_track import ConeTrack, flat_opendrive
from cone_racing.perception.cone_detector import ConeDetector, pack_cones, ConeMemory
from cone_racing.envs.cone_mpc import ConeMPC, action_path


class GeometryTests(unittest.TestCase):
    def test_closed_length_and_boundary(self):
        track = ConeTrack()
        points, _ = track.pose(np.linspace(0, 300, 30001))
        self.assertTrue(np.allclose(points[0], points[-1]))
        self.assertAlmostEqual(np.linalg.norm(np.diff(points, axis=0), axis=1).sum(), 300, places=4)
        for cone in track.cones:
            self.assertAlmostEqual(abs(track.project(cone)[1]), 2.5, places=2)
        self.assertEqual(len(track.cones), 248)

    def test_progress_wrap_and_local_coordinates(self):
        track = ConeTrack()
        self.assertAlmostEqual(track.delta(0.2, 299.8), 0.4)
        self.assertAlmostEqual(track.delta(299.8, 0.2), -0.4)
        for s in [0, 60, 120, 180, 240, 299.9]:
            p, yaw = track.pose(s)
            normal = np.array([-np.sin(yaw), np.cos(yaw)])
            projected, error, _ = track.project(p+normal*1.2)
            self.assertLess(abs(track.delta(projected, s)), 0.02)
            self.assertAlmostEqual(error, 1.2, places=2)

    def test_pad_xml(self):
        import xml.etree.ElementTree as ET
        root = ET.fromstring(flat_opendrive())
        self.assertEqual(root.find('road').attrib['length'], '180')


class PerceptionTests(unittest.TestCase):
    def test_pixel_detection_depth_and_mask(self):
        import cv2
        detector = ConeDetector()
        image = np.zeros((540, 960, 4), np.uint8)
        cv2.fillPoly(image, [np.array([[480, 275], [470, 300], [490, 300]])], (0, 120, 255, 255))
        depth = np.zeros_like(image)
        value = round(10/1000*16777215)
        depth[:, :, 2], depth[:, :, 1], depth[:, :, 0] = value & 255, (value >> 8) & 255, (value >> 16) & 255
        transform = np.eye(4)
        transform[2, 3] = 1
        rows = detector.detect(image, depth, transform)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0, 0], 10, places=3)
        self.assertLess(abs(rows[0, 1]), 0.1)
        packed = pack_cones(rows).reshape(24, 4)
        self.assertEqual(packed[:, 3].sum(), 1)
        self.assertTrue(np.all(packed[1:] == 0))

    def test_memory_moves_with_vehicle_and_expires(self):
        memory = ConeMemory()
        memory.update(np.array([[10, 2, 1]]), np.eye(4), 0)
        moved = np.eye(4)
        moved[0, 3] = 1
        rows = memory.update(np.empty((0, 3)), moved, 0.1)
        self.assertAlmostEqual(rows[0, 0], 9)
        self.assertEqual(len(memory.update(np.empty((0, 3)), moved, 0.3)), 0)


class ControllerTests(unittest.TestCase):
    def test_qp_startup_turn_and_terminal_dynamics(self):
        for speed, yaw in [(0, 0), (3, 0), (3, 3.13), (3, -3.13), (9, 0)]:
            mpc = ConeMPC()
            reference = action_path(np.array([0.4, 0, 0.8, 0, -1]), speed)
            rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            reference[:, :2] = reference[:, :2] @ rotation.T
            reference[:, 3] += yaw
            command, status = mpc.solve(np.array([0, 0, speed, yaw]), reference)
            self.assertIn(status, ('optimal', 'optimal_inaccurate'))
            self.assertTrue(np.isfinite(command).all())
            for k in range(mpc.horizon):
                prediction = mpc.As[k].value @ mpc.z.value[:, k] + mpc.Bs[k].value @ mpc.u.value[:, k] + mpc.cs[k].value
                np.testing.assert_allclose(prediction, mpc.z.value[:, k+1], atol=1e-5)


if __name__ == '__main__':
    unittest.main()
