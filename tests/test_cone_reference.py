"""Physical time/arc-length reference checks, without simulator startup."""
import unittest
import numpy as np
from cone_racing.settings import load_config
from cone_racing.envs.cone_mpc import action_path,full_action_curve,action_control_points


class ReferenceSamplingTests(unittest.TestCase):
    def setUp(self):
        self.c=load_config()['action']
        self.c['reference_sampling']='arc_length'

    def test_startup_reference_matches_acceleration_and_time(self):
        r=action_path(np.zeros(5),0,horizon=24,dt=.05,config=self.c)
        self.assertAlmostEqual(r[1,0],.5*self.c['speed_ramp']*.05**2)
        self.assertAlmostEqual(r[-1,0],.5*self.c['speed_ramp']*1.2**2)
        self.assertAlmostEqual(r[0,2],0)

    def test_curved_path_displacement_matches_reference_speed(self):
        r=action_path(np.array([1,-1,-1,0,1]),6,horizon=24,dt=.05,config=self.c)
        displacement=np.linalg.norm(np.diff(r[:,:2],axis=0),axis=1)
        expected=(r[:-1,2]+r[1:,2])*.5*.05
        np.testing.assert_allclose(displacement,expected,rtol=.025,atol=.002)

    def test_deceleration_starts_from_measured_speed(self):
        r=action_path(np.array([0,0,0,0,-1]),9,horizon=24,dt=.05,config=self.c)
        self.assertAlmostEqual(r[0,2],9)
        self.assertAlmostEqual(r[-1,2],9-self.c['speed_ramp']*1.2)

    def test_horizon_continues_past_last_point_without_duplicate_positions(self):
        r=action_path(np.array([0,0,0,-1,1]),10,horizon=24,dt=.05,config=self.c)
        self.assertAlmostEqual(r[-1,0],12)
        np.testing.assert_allclose(np.diff(r[:,0]),.5)
        np.testing.assert_allclose(r[:,2],10)

    def test_full_curve_passes_both_control_points(self):
        action=np.array([.4,.3,-.2,-.1,0])
        points,_=action_control_points(action,self.c)
        curve=full_action_curve(action,self.c)
        for point in points:
            index=int(np.argmin(abs(curve[:,0]-point[0])))
            np.testing.assert_allclose(curve[index,:2],point,atol=1e-12)

    def test_legacy_mode_preserves_original_startup_sampling(self):
        self.c['reference_sampling']='legacy_x'
        r=action_path(np.zeros(5),0,horizon=24,dt=.05,config=self.c)
        self.assertAlmostEqual(r[1,0],self.c['speed_ramp']*.05**2)
        self.assertAlmostEqual(r[-1,0],1.125)


if __name__=='__main__':
    unittest.main()
