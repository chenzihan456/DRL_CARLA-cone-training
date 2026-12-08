"""Shared arguments and deterministic sensor-only baseline for diagnostics."""
import argparse
import sys
from copy import deepcopy
import numpy as np
from cone_racing.envs.cone_track_env import EnvConfig
from cone_racing.settings import DEFAULT_CONFIG, load_config, validate_config


def parser(description):
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument('--config', default=str(DEFAULT_CONFIG))
    selected, _ = preliminary.parse_known_args(sys.argv[1:])
    p = argparse.ArgumentParser(description=description)
    try:
        settings=load_config(selected.config)
    except (OSError, ValueError) as error:
        p.error(str(error))
    p.settings=settings
    e=settings['environment']
    p.add_argument('--config', default=selected.config, help='YAML configuration file')
    p.set_defaults(_settings=settings)
    p.add_argument('--host', default=e['host'])
    p.add_argument('--port', type=int, default=e['port'])
    p.add_argument('--fps', type=int, choices=[10, 20, 30], default=e['fps'])
    p.add_argument('--observation', choices=['vision', 'truth'], default=e['observation'])
    p.add_argument('--reuse-world', action='store_true', default=e['reuse_world'])
    p.add_argument('--no-reuse-world', dest='reuse_world', action='store_false', default=argparse.SUPPRESS)
    p.add_argument('--seed', type=int, default=settings['training']['seed'])
    p.add_argument('--fixed-start', action='store_true', default=not e['random_start'])
    p.add_argument('--random-start', dest='fixed_start', action='store_false', default=argparse.SUPPRESS)
    p.add_argument('--max-seconds', type=float, default=e['max_seconds'])
    p.add_argument('--weather-randomization', action='store_true', default=e['weather_randomization'])
    p.add_argument('--no-weather-randomization', dest='weather_randomization', action='store_false', default=argparse.SUPPRESS)
    p.add_argument('--dropout', type=float, default=e['dropout'])
    p.add_argument('--position-noise', type=float, default=e['position_noise'])
    return p


def config(args):
    s=effective_config(args)
    extras={k:v for k,v in s['environment'].items() if k not in (
        'host','port','fps','observation','reuse_world','max_seconds','random_start',
        'weather_randomization','dropout','position_noise')}
    return EnvConfig(host=args.host, port=args.port, observation=args.observation, dt=1/args.fps,
                     reuse_world=args.reuse_world, random_start=not args.fixed_start,
                     max_seconds=args.max_seconds, weather_randomization=args.weather_randomization,
                     dropout=args.dropout, position_noise=args.position_noise, **extras,
                     **{key:s[key] for key in ('map','track','perception','action','mpc','reward','termination','control','visualization')})


def arguments(args):
    return {k:v for k,v in vars(args).items() if not k.startswith('_')}


def effective_config(args):
    s=deepcopy(args._settings)
    for key, attr in [('host','host'),('port','port'),('fps','fps'),('observation','observation'),
                      ('reuse_world','reuse_world'),('max_seconds','max_seconds'),
                      ('weather_randomization','weather_randomization'),('dropout','dropout'),('position_noise','position_noise')]:
        s['environment'][key]=getattr(args,attr)
    s['environment']['random_start']=not args.fixed_start
    s['training']['seed']=args.seed
    for key in ('steps','resume','from_scratch','logdir','device'):
        if hasattr(args,key):s['training'][key]=getattr(args,key)
    for key,attr in [('n_steps','n_steps'),('batch_size','batch_size'),('n_epochs','epochs')]:
        if hasattr(args,attr):s['ppo'][key]=getattr(args,attr)
    return validate_config(s)


def cone_baseline(observation, settings=None):
    """Diagnostic midpoint follower. Reads policy observation only, never map."""
    s=settings if settings is not None else load_config()
    rows = observation[:-9].reshape(-1, 4)
    xy = rows[rows[:, 3] > 0.5, :2]*s['perception']['max_range']
    centers = []
    for low, high in [(2, 9), (9, 19)]:
        group = xy[(xy[:, 0] >= low) & (xy[:, 0] < high)]
        left, right = group[group[:, 1] < 0], group[group[:, 1] >= 0]
        if len(left) and len(right):
            centers.append((np.median(left[:, 1])+np.median(right[:, 1]))/2)
        elif len(group):
            y = np.median(group[:, 1])
            centers.append(y-np.sign(y)*s['track']['width']/2)
        else:
            centers.append(0.)
    return np.array([np.clip(centers[0]/s['action']['y1_limit'], -1, 1), -0.5,
                     np.clip(centers[1]/s['action']['y2_limit'], -1, 1), -0.5, -1], dtype=np.float32)
