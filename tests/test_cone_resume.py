"""Checkpoint selection checks; no CARLA or training is started."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile
from cone_racing.training import find_latest_checkpoint, main


class ResumeSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='cone_resume_test_')
        self.root = Path(self.temporary.name).resolve()
        self.assertEqual(self.root.parent, Path(tempfile.gettempdir()).resolve())

    def tearDown(self):
        self.temporary.cleanup()

    def checkpoint(self, directory, filename, steps, timestamp, training=True):
        run = self.root/directory
        run.mkdir(exist_ok=True)
        config = {'environment': {}, 'training' if training else 'evaluation': {}}
        (run/'config.json').write_text(json.dumps(config), encoding='utf-8')
        path = run/filename
        with ZipFile(path, 'w') as archive:
            archive.writestr('data', json.dumps({'num_timesteps': steps}))
            archive.writestr('policy.pth', b'test')
            archive.writestr('policy.optimizer.pth', b'test')
        os.utime(str(path), (timestamp, timestamp))
        return path.resolve()

    def test_latest_saved_branch_and_interruption_win(self):
        self.checkpoint('old', 'final_model.zip', 500224, 100)
        self.checkpoint('new', 'cone_ppo_300352_steps.zip', 300352, 200)
        expected = self.checkpoint('new', 'interrupted_model.zip', 305123, 300)
        self.assertEqual(find_latest_checkpoint(self.root), expected)

    def test_skip_smoke_evaluation_and_partial_save(self):
        expected = self.checkpoint('real', 'cone_ppo_380352_steps.zip', 380352, 100)
        self.checkpoint('cone_ppo_smoke', 'final_model.zip', 32, 300)
        self.checkpoint('evaluation', 'final_model.zip', 999999, 300, training=False)
        broken = self.root/'real'/'final_model.zip'
        broken.write_bytes(b'incomplete ZIP')
        self.assertEqual(find_latest_checkpoint(self.root), expected)

    def test_missing_model_does_not_silently_start_fresh(self):
        with self.assertRaises(FileNotFoundError):
            find_latest_checkpoint(self.root)

    def test_ctrl_c_saves_progress_without_starting_real_training(self):
        saved = self.checkpoint('prior', 'cone_ppo_380352_steps.zip', 380352, 100)
        output = self.root/'continuation'
        model, env = Mock(), Mock()
        model.num_timesteps = 380352
        model.learn.side_effect = KeyboardInterrupt
        model.save.side_effect = lambda filename: Path(filename).write_bytes(b'mocked save')
        argv = ['train_cone.py', '--resume', str(saved), '--logdir', str(output), '--steps', '500000']
        with patch('sys.argv', argv), \
             patch('sb3_contrib.RecurrentPPO.load', return_value=model), \
             patch('cone_racing.training.check_resume_policy'), \
             patch('cone_racing.envs.cone_track_env.ConeTrackEnv', return_value=env), \
             patch('stable_baselines3.common.monitor.Monitor', return_value=env):
            main()
        self.assertEqual(model.learn.call_args.kwargs['total_timesteps'], 119648)
        self.assertFalse(model.learn.call_args.kwargs['reset_num_timesteps'])
        self.assertEqual((output/'interrupted_model.zip').read_bytes(), b'mocked save')
        env.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
