"""Continue cone PPO training to a cumulative step target, or start afresh."""
from pathlib import Path
from datetime import datetime
import json
from dataclasses import asdict
from zipfile import ZipFile, BadZipFile
from cone_racing.cli import parser, config, arguments, effective_config
from cone_racing.settings import project_path, save_config
from cone_racing.tracks.map_catalog import create_track, snapshot_map


def find_latest_checkpoint(log_root):
    """Find the most recently saved model in a real cone training run.

    Inspect ZIP metadata without importing weights or connecting to CARLA.
    Incomplete saves are skipped; preview/evaluation/smoke runs are excluded.
    """
    candidates = []
    for config_path in Path(log_root).glob('*/config.json'):
        try:
            saved_config = json.loads(config_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if 'training' not in saved_config or 'environment' not in saved_config:
            continue
        if 'smoke' in config_path.parent.name:
            continue
        for checkpoint in config_path.parent.glob('*.zip'):
            if checkpoint.name not in ('final_model.zip', 'interrupted_model.zip') and not (
                    checkpoint.name.startswith('cone_ppo_') and checkpoint.name.endswith('_steps.zip')):
                continue
            try:
                with ZipFile(checkpoint) as archive:
                    data = json.loads(archive.read('data'))
                    # Metadata-only test fixtures and partial model files are invalid.
                    if not {'policy.pth', 'policy.optimizer.pth'} <= set(archive.namelist()):
                        raise ValueError('Missing policy or optimizer')
                steps = int(data['num_timesteps'])
                candidates.append((checkpoint.stat().st_mtime_ns, steps, checkpoint))
            except (OSError, ValueError, KeyError, BadZipFile) as error:
                print('Skipping incomplete checkpoint %s: %s' % (checkpoint, error), flush=True)
    if not candidates:
        raise FileNotFoundError('No saved cone training model found under %s' % log_root)
    return max(candidates, key=lambda item: (item[0], item[1]))[2].resolve()


def check_resume_policy(model, settings):
    """Do not silently ignore incompatible architecture settings on resume."""
    policy=model.policy
    requested=settings['policy']
    actual=dict(lstm_hidden_size=policy.lstm_actor.hidden_size,
                n_lstm_layers=policy.lstm_actor.num_layers,
                shared_lstm=policy.shared_lstm,
                enable_critic_lstm=policy.enable_critic_lstm,
                actor_layers=[layer.out_features for layer in policy.mlp_extractor.policy_net if hasattr(layer,'out_features')],
                critic_layers=[layer.out_features for layer in policy.mlp_extractor.value_net if hasattr(layer,'out_features')])
    mismatch=[key for key,value in actual.items() if requested[key] != value]
    if requested['name']!='MlpLstmPolicy' or mismatch:
        raise ValueError('YAML policy architecture differs from checkpoint (%s). Use matching settings or --from-scratch.' % ', '.join(mismatch))
    expected_dim=4*settings['perception']['cone_count']+9
    if model.observation_space.shape != (expected_dim,) or model.action_space.shape != (5,):
        raise ValueError('Checkpoint observation/action dimensions do not match YAML; changing cone_count requires a new model.')


def main():
    p = parser(__doc__)
    training=p.settings['training']
    ppo=p.settings['ppo']
    p.add_argument('--steps', type=int, default=training['steps'],
                   help='Cumulative environment-step target, including the checkpoint (default: 500000)')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--resume', default=training['resume'],
                        help='Checkpoint path, or auto to resume the latest saved cone model (default: auto)')
    source.add_argument('--from-scratch', action='store_true', default=training['from_scratch'],
                        help='Explicitly create a new policy instead of resuming')
    p.add_argument('--logdir', default=training['logdir'])
    p.add_argument('--device', default=training['device'])
    p.add_argument('--n-steps', type=int, default=ppo['n_steps'])
    p.add_argument('--batch-size', type=int, default=ppo['batch_size'])
    p.add_argument('--epochs', type=int, default=ppo['n_epochs'])
    p.add_argument('--dry-run', action='store_true', help='Show effective YAML and selected checkpoint without starting CARLA or training')
    args = p.parse_args()
    # An explicitly chosen checkpoint takes precedence over a YAML scratch default.
    import sys
    if any(arg=='--resume' or arg.startswith('--resume=') for arg in sys.argv[1:]):
        args.from_scratch=False
    if args.steps < 1 or args.n_steps < 2 or args.batch_size < 2:
        p.error('steps >= 1, n-steps >= 2 and batch-size >= 2 required')
    try:
        settings=effective_config(args)
    except ValueError as error:
        p.error(str(error))
    log_root=project_path(settings['training']['log_root'])
    # Validate map geometry offline before making any simulator connection.
    selected_track=create_track(settings['map'],settings['track'])
    resume_path, model, start_steps = None, None, 0
    if not args.from_scratch:
        if args.resume == 'auto':
            try:
                resume_path = find_latest_checkpoint(log_root)
            except FileNotFoundError as error:
                p.error(str(error) + '. Use --from-scratch only to deliberately start a new policy.')
        else:
            resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = project_path(resume_path)
        if not resume_path.is_file():
            p.error('Checkpoint not found: %s. Specify --resume PATH or --from-scratch.' % resume_path)
        with ZipFile(resume_path) as archive:
            start_steps=int(json.loads(archive.read('data'))['num_timesteps'])
    if args.dry_run:
        print(json.dumps(dict(checkpoint=str(resume_path) if resume_path else None,
            saved_steps=start_steps, target_steps=args.steps,
            map_id=selected_track.map_id,
            additional_steps=max(0,args.steps-start_steps), effective_config=settings), indent=2, ensure_ascii=False))
        return
    if args.steps <= start_steps:
        print('Checkpoint already has %d steps; target is %d. No training started.' %
              (start_steps, args.steps), flush=True)
        return
    print('Selected map: %s (%s)' % (selected_track.map_id,settings['map']['path']),flush=True)
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import CheckpointCallback
    from sb3_contrib import RecurrentPPO
    from cone_racing.envs.cone_track_env import ConeTrackEnv
    if resume_path is not None:
        model = RecurrentPPO.load(str(resume_path), device=args.device,
                                  **settings['ppo'], verbose=1)
        start_steps = int(model.num_timesteps)
        check_resume_policy(model,settings)
        print('Resuming checkpoint: %s (%d saved steps)' % (resume_path, start_steps), flush=True)
    remaining_steps = args.steps - start_steps
    if remaining_steps <= 0:
        print('Checkpoint already has %d steps; target is %d. No training started.' %
              (start_steps, args.steps), flush=True)
        return
    prefix = 'cone_resume_' if resume_path else 'cone_'
    logdir = project_path(args.logdir) if args.logdir else log_root/(prefix+datetime.now().strftime('%Y%m%d_%H%M%S'))
    logdir.mkdir(parents=True, exist_ok=False)
    cfg = config(args)
    (logdir/'config.json').write_text(json.dumps(dict(
        environment=asdict(cfg), training=arguments(args), effective_config=settings,
        continuation=dict(checkpoint=str(resume_path) if resume_path else None,
                          start_steps=start_steps, target_steps=args.steps,
                          additional_steps_requested=remaining_steps)), indent=2), encoding='utf-8')
    save_config(logdir/'resolved_config.yaml',settings)
    snapshot_map(logdir,settings)
    env = None
    try:
        env = Monitor(ConeTrackEnv(cfg), str(logdir), info_keywords=('end_reason', 'progress_m', 'solver_failure_rate'))
        if model is None:
            policy=settings['policy']
            policy_kwargs={k:policy[k] for k in ('lstm_hidden_size','n_lstm_layers','shared_lstm','enable_critic_lstm','log_std_init')}
            policy_kwargs['net_arch']=dict(pi=policy['actor_layers'],vf=policy['critic_layers'])
            model = RecurrentPPO(policy['name'], env, seed=args.seed, device=args.device,
                                 **settings['ppo'], policy_kwargs=policy_kwargs,
                                 tensorboard_log=str(logdir), verbose=1)
        else:
            model.set_env(env, force_reset=True)
            model.tensorboard_log = str(logdir)
        model.set_random_seed(args.seed)
        print('Training from %d toward %d cumulative steps (%d additional requested).' %
              (start_steps, args.steps, remaining_steps), flush=True)
        model.learn(total_timesteps=remaining_steps, reset_num_timesteps=False,
                    callback=CheckpointCallback(
            save_freq=settings['training']['checkpoint_freq'], save_path=str(logdir), name_prefix='cone_ppo'))
        model.save(str(logdir/'final_model'))
        print('Saved:', logdir/'final_model.zip', flush=True)
    except KeyboardInterrupt:
        if model is not None and env is not None:
            # Save current progress on Ctrl+C, so the next launch can find it.
            temporary = logdir/'interrupted_model.tmp.zip'
            model.save(str(temporary))
            temporary.replace(logdir/'interrupted_model.zip')
            print('Interrupted; saved %d steps to %s' %
                  (model.num_timesteps, logdir/'interrupted_model.zip'), flush=True)
        else:
            raise
    finally:
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
