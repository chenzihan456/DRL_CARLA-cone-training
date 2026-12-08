"""Offline geometry, selection and snapshot tests for the map library."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from cone_racing.cli import parser,config
from cone_racing.settings import load_config,PROJECT_ROOT
from cone_racing.tracks.map_catalog import create_track,read_map_definition,snapshot_map
from cone_racing.tracks.spline_track import SplineConeTrack


class MapTests(unittest.TestCase):
    def test_yaml_selection_reaches_environment_config(self):
        with patch('sys.argv',['entry','--config','config/technical.yaml']):
            args=parser('test').parse_args()
            cfg=config(args)
        self.assertEqual(cfg.map['id'],'technical_300')
        self.assertIsInstance(create_track(cfg.map,cfg.track),SplineConeTrack)

    def test_old_map_keeps_original_geometry(self):
        settings=load_config('config/stadium.yaml')
        self.assertEqual(settings['map']['id'],'stadium_300')
        track=create_track(settings['map'],settings['track'])
        self.assertEqual(len(track.cones),248)
        point,yaw=track.pose(0)
        np.testing.assert_allclose(point,[0,-20])
        self.assertEqual(yaw,0)

    def test_technical_map_closed_length_direction_changes_and_pad_bounds(self):
        settings=load_config('config/technical.yaml')
        self.assertEqual(settings['map']['id'],'technical_300')
        track=create_track(settings['map'],settings['track'])
        s=np.linspace(0,300,30001)
        xy,yaw=track.pose(s)
        np.testing.assert_allclose(xy[0],xy[-1],atol=1e-9)
        self.assertAlmostEqual(yaw[0],yaw[-1],places=9)
        self.assertAlmostEqual(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum(),300,places=3)
        curvature=track.curvature(s)
        self.assertTrue(np.any(curvature>0))
        self.assertTrue(np.any(curvature<0))
        self.assertGreater(1/np.max(np.abs(curvature)),12)
        self.assertTrue(np.all(np.abs(track.cones).max(axis=0)<[88,53]))
        for p in track.cones[::8]:
            self.assertAlmostEqual(abs(track.project(p)[1]),2.5,places=2)
        self.assertAlmostEqual(track.delta(.2,299.8),.4)

    def test_map_snapshot_is_self_contained(self):
        settings=load_config('config/technical.yaml')
        with tempfile.TemporaryDirectory(prefix='cone_map_test_') as directory:
            root=Path(directory).resolve()
            self.assertEqual(root.parent,Path(tempfile.gettempdir()).resolve())
            snapshot_map(root,settings)
            selected,geometry=read_map_definition(root/'map_definition.yaml',PROJECT_ROOT)
            track=create_track(selected,geometry)
            original=create_track(settings['map'],settings['track'])
            np.testing.assert_allclose(track.cones,original.cones)
            self.assertEqual(track.opendrive_text,original.opendrive_text)

    def test_missing_map_rejected_before_simulation(self):
        with self.assertRaises(FileNotFoundError):
            read_map_definition('maps/does_not_exist/map.yaml',PROJECT_ROOT)

    def test_crossing_track_is_rejected(self):
        points=[[-40,-25],[0,0],[40,25],[40,-25],[0,0],[-40,25],[-60,0]]
        with self.assertRaises(ValueError):
            SplineConeTrack(points)


if __name__=='__main__':
    unittest.main()
