"""Evaluate recurrent PPO or a cone-only diagnostic baseline on held-out seeds."""
import csv
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from cone_racing.cli import parser, config, cone_baseline, arguments, effective_config
from cone_racing.settings import project_path, save_config
from cone_racing.tracks.map_catalog import snapshot_map


def main():
    p = parser(__doc__)
    policy = p.add_mutually_exclusive_group(required=True)
    policy.add_argument('--model')
    policy.add_argument('--baseline', action='store_true')
    p.add_argument('--episodes', type=int, default=p.settings['evaluation']['episodes'])
    p.add_argument('--output', default=p.settings['evaluation']['output'])
    args = p.parse_args()
    from cone_racing.envs.cone_track_env import ConeTrackEnv
    if args.episodes < 1:
        p.error('episodes must be positive')
    model = None
    if args.model:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(str(project_path(args.model)), device=args._settings['training']['device'])
    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    cfg = config(args)
    settings=effective_config(args)
    settings['evaluation'].update(episodes=args.episodes,output=args.output)
    (output/'config.json').write_text(json.dumps(dict(environment=asdict(cfg), evaluation=arguments(args), effective_config=settings), indent=2), encoding='utf-8')
    save_config(output/'resolved_config.yaml',settings)
    snapshot_map(output,settings)
    rows, trajectory = [], []
    env = None
    try:
        env = ConeTrackEnv(cfg)
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=args.seed+episode)
            lstm = None
            episode_start = np.ones(1, dtype=bool)
            errors, detection_errors, detected, truths, matched = [], [], 0, 0, 0
            total_reward, done = 0, False
            while not done:
                if model is None:
                    action = cone_baseline(obs,settings)
                else:
                    action, lstm = model.predict(obs, state=lstm, episode_start=episode_start, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode_start[:] = done
                total_reward += reward
                errors.append(info['cross_track_error'])
                if info['cone_position_error_m'] is not None:
                    detection_errors.append(info['cone_position_error_m'])
                detected += info['detected_cones']
                truths += info['visible_truth_cones']
                matched += info['matched_cones']
                trajectory.append(dict(episode=episode, step=env.steps, **info))
                if env.steps % 100 == 0:
                    print('Episode %d: step %d, progress %.1f m, detections %d' %
                          (episode, env.steps, info['progress_m'], info['detected_cones']), flush=True)
            row = dict(episode=episode, seed=args.seed+episode, policy='ppo' if model else 'baseline',
                       observation=args.observation, reward=total_reward, end_reason=info['end_reason'],
                       success=info['is_success'], progress_m=info['progress_m'],
                       duration_s=env.steps*env.config.dt, cross_track_rmse_m=float(np.sqrt(np.mean(np.square(errors)))),
                       max_cross_track_m=float(np.max(np.abs(errors))), solver_failure_rate=info['solver_failure_rate'],
                       detector_precision=matched/max(1, detected), detector_recall=matched/max(1, truths),
                       cone_position_error_m=float(np.mean(detection_errors)) if detection_errors else None)
            rows.append(row)
            print(json.dumps(row), flush=True)
            # Keep partial results if a later episode or sensor fails.
            (output/'episodes.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        summary = dict(episodes=len(rows), success_rate=float(np.mean([r['success'] for r in rows])),
                       collision_rate=float(np.mean([r['end_reason']=='collision' for r in rows])),
                       departure_rate=float(np.mean([r['end_reason']=='out_of_bounds' for r in rows])),
                       mean_cross_track_rmse_m=float(np.mean([r['cross_track_rmse_m'] for r in rows])),
                       mean_solver_failure_rate=float(np.mean([r['solver_failure_rate'] for r in rows])))
        (output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(json.dumps(summary), flush=True)
    finally:
        if trajectory:
            with (output/'trajectory.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(trajectory[0]))
                writer.writeheader()
                writer.writerows(trajectory)
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
