"""YAML wiring and compatibility checks without starting CARLA."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np
from cone_racing.cli import parser, config, effective_config
from cone_racing.settings import load_config, save_config, validate_config
from cone_racing.envs.cone_mpc import action_path, ConeMPC
from cone_racing.envs.cone_track_env import ConeTrackEnv
from cone_racing.training import main


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='cone_config_test_')
        self.root=Path(self.temporary.name).resolve()
        self.assertEqual(self.root.parent,Path(tempfile.gettempdir()).resolve())

    def tearDown(self):
        self.temporary.cleanup()

    def test_yaml_override_cli_priority_and_environment_wiring(self):
        path=self.root/'experiment.yaml'
        path.write_text('environment:\n  fps: 10\nreward:\n  cross_track: 2.4\nppo:\n  ent_coef: 0.003\nperception:\n  cone_count: 12\n',encoding='utf-8')
        with patch('sys.argv',['entry','--config',str(path),'--fps','30']):
            args=parser('test').parse_args()
            c=config(args)
            effective=effective_config(args)
        self.assertAlmostEqual(c.dt,1/30)
        self.assertEqual(c.reward['cross_track'],2.4)
        self.assertEqual(c.perception['cone_count'],12)
        self.assertEqual(effective['ppo']['ent_coef'],0.003)
        # Test the real observation assembler without constructing a CARLA world.
        env=ConeTrackEnv.__new__(ConeTrackEnv)
        env.config=c
        env._np_random=np.random.default_rng(0)
        env.detections=np.array([[5,2,0.8]],dtype=np.float32)
        env._state=lambda:(None,0,4,0,0)
        env.player=Mock()
        env.player.get_control.return_value.steer=0
        env.prev_action=np.zeros(5)
        obs=env._observation()
        self.assertEqual(obs.shape,(57,))
        self.assertAlmostEqual(obs[-9],0.5)
        target=self.root/'resolved.yaml'
        save_config(target,effective)
        self.assertEqual(load_config(target),effective)

    def test_unknown_keys_and_inconsistent_limits_are_rejected(self):
        path=self.root/'bad.yaml'
        path.write_text('reward:\n  cross_trak: 2\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Unknown YAML parameter'):
            load_config(path)
        s=load_config()
        s['action']['speed_max']=11
        with self.assertRaisesRegex(ValueError,'speed_max'):
            validate_config(s)

    def test_action_and_mpc_use_configured_speed_limits(self):
        s=load_config()
        action=s['action'].copy()
        action.update(speed_min=2,speed_max=4)
        ref=action_path(np.array([0,0,0,0,1]),4,config=action)
        np.testing.assert_allclose(ref[:,2],4)
        limits=s['mpc'].copy()
        limits['speed_max']=6
        mpc=ConeMPC(config=limits)
        _,status=mpc.solve(np.array([0,0,9,0]),ref)
        self.assertEqual(status,'infeasible')

    def test_dry_run_applies_training_yaml_without_env_or_learning(self):
        path=self.root/'dry.yaml'
        path.write_text('training:\n  steps: 800000\nppo:\n  n_steps: 256\n',encoding='utf-8')
        output=StringIO()
        with patch('sys.argv',['train_cone.py','--config',str(path),'--from-scratch','--dry-run']), \
             patch('cone_racing.envs.cone_track_env.ConeTrackEnv',side_effect=AssertionError('Must not connect')), \
             redirect_stdout(output):
            main()
        data=json.loads(output.getvalue())
        self.assertEqual(data['target_steps'],800000)
        self.assertEqual(data['effective_config']['ppo']['n_steps'],256)
        self.assertIsNone(data['checkpoint'])


if __name__=='__main__':
    unittest.main()
