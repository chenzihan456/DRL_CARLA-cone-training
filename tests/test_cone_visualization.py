"""Debug overlay tests with fake CARLA objects; no simulator connection."""
from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import numpy as np
from cone_racing.settings import load_config
from cone_racing.visualization import world_control_points,draw_planning_overlay


class PlanningDisplayTests(unittest.TestCase):
    def setUp(self):
        self.settings=load_config()['visualization']
        self.settings['enabled']=True
        self.api=SimpleNamespace(Location=lambda **kw:SimpleNamespace(**kw),Color=lambda *rgb:rgb)
        self.debug=Mock()

    def test_control_points_use_vehicle_heading(self):
        result=world_control_points(np.zeros(5),[10,20],np.pi/2,load_config()['action'])
        np.testing.assert_allclose(result,[[10,26],[10,33]],atol=1e-10)

    def test_draw_bounded_reference_and_points_without_modifying_data(self):
        self.settings.update(max_segments=5,show_control_points=True,show_mpc_prediction=False)
        reference=np.column_stack((np.linspace(0,10,101),np.zeros(101)))
        original=reference.copy()
        points=np.array([[6,0],[13,0]])
        draw_planning_overlay(self.debug,self.api,reference,points,reference,0.1,self.settings)
        self.assertEqual(self.debug.draw_line.call_count,5)
        self.assertEqual(self.debug.draw_string.call_count,2)
        self.assertEqual(self.debug.draw_point.call_count,0)
        self.assertTrue(all(call.args[1]=='.' for call in self.debug.draw_string.call_args_list))
        kwargs=self.debug.draw_line.call_args.kwargs
        self.assertEqual(kwargs['color'],tuple(self.settings['path_color']))
        self.assertFalse(kwargs['persistent_lines'])
        self.assertAlmostEqual(self.debug.draw_line.call_args.args[0].z,0.4)
        np.testing.assert_array_equal(reference,original)

    def test_disabled_overlay_makes_no_debug_calls(self):
        self.settings['enabled']=False
        draw_planning_overlay(self.debug,self.api,np.zeros((2,2)),[],None,0,self.settings)
        self.assertFalse(self.debug.mock_calls)

    def test_prediction_is_optional_and_distinct(self):
        self.settings.update(show_control_points=False,show_mpc_prediction=True)
        reference=np.array([[0,0],[2,0]])
        prediction=np.array([[0,0],[1.9,0.1]])
        draw_planning_overlay(self.debug,self.api,reference,[],prediction,0,self.settings)
        colors=[call.kwargs['color'] for call in self.debug.draw_line.call_args_list]
        self.assertEqual(colors,[tuple(self.settings['path_color']),tuple(self.settings['prediction_color'])])


if __name__=='__main__':
    unittest.main()
