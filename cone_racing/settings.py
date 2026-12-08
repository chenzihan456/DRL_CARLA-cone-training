"""Read and validate YAML before connecting to CARLA or loading a policy."""
from copy import deepcopy
from pathlib import Path
import math
import yaml
from cone_racing.tracks.map_catalog import read_map_definition

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT/'config'/'train.yaml'

# Names are schema, not a second set of parameter values.
_KEYS = {
    'map': 'path id name kind opendrive definition_sha256 opendrive_sha256 control_points',
    'training': 'steps resume from_scratch log_root logdir device seed checkpoint_freq',
    'ppo': 'learning_rate n_steps batch_size n_epochs gamma gae_lambda clip_range clip_range_vf normalize_advantage ent_coef vf_coef max_grad_norm target_kl use_sde',
    'policy': 'name lstm_hidden_size n_lstm_layers shared_lstm enable_critic_lstm actor_layers critic_layers log_std_init',
    'environment': 'host port fps observation reuse_world max_seconds random_start weather_randomization dropout position_noise vehicle rpc_timeout sensor_timeout settle_seconds spawn_lateral_noise',
    'track': 'length radius width straight_spacing bend_spacing',
    'perception': 'width height fov max_range cone_count camera_x camera_z camera_pitch memory_seconds hsv_lower hsv_upper speed_scale lateral_speed_scale yaw_rate_scale',
    'action': 'reference_sampling curve_samples speed_min speed_max speed_ramp x1_range x2_range y1_limit y2_limit',
    'mpc': 'horizon_seconds speed_min speed_max acceleration_min acceleration_max steering_limit steering_rate state_weights input_weights change_weights terminal_multiplier solver',
    'reward': 'progress cross_track heading time control_change solver_failure lap_complete collision out_of_bounds stalled reverse timeout',
    'termination': 'stalled_seconds reverse_seconds stopped_speed reverse_delta checkpoint_distance cone_collision_radius',
    'control': 'throttle_offset throttle_acceleration_scale brake_acceleration_scale',
    'evaluation': 'episodes output',
    'preview': 'output steps',
    'visualization': 'enabled show_control_points show_full_path show_mpc_prediction draw_every_n_steps max_segments height life_time thickness path_color full_path_color control_point_color prediction_color',
}


def project_path(path):
    value = Path(path).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT/value


def _merge(base, overrides, prefix=''):
    for key, value in overrides.items():
        location = prefix+str(key)
        if key not in base:
            raise ValueError('Unknown YAML parameter: '+location)
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(location+' must be a mapping')
            _merge(base[key], value, location+'.')
        else:
            base[key] = value
    return base


def validate_config(c):
    if set(c) != set(_KEYS):
        raise ValueError('Invalid YAML sections: missing=%s unknown=%s' % (set(_KEYS)-set(c),set(c)-set(_KEYS)))
    for name, keys in _KEYS.items():
        if not isinstance(c[name],dict) or set(c[name]) != set(keys.split()):
            raise ValueError('Invalid or missing parameters in YAML section: '+name)
    def positive(section, *keys):
        for key in keys:
            value = c[section][key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('%s.%s must be a finite positive number' % (section, key))
    positive('training', 'steps', 'checkpoint_freq')
    positive('ppo', 'learning_rate', 'n_steps', 'batch_size', 'n_epochs', 'max_grad_norm')
    positive('environment', 'fps', 'max_seconds', 'sensor_timeout', 'rpc_timeout')
    positive('perception', 'width', 'height', 'max_range', 'cone_count', 'memory_seconds',
             'speed_scale', 'lateral_speed_scale', 'yaw_rate_scale')
    positive('mpc', 'horizon_seconds', 'speed_max', 'steering_limit', 'steering_rate')
    positive('track', 'length', 'radius', 'width', 'straight_spacing', 'bend_spacing')
    positive('action','speed_ramp','y1_limit','y2_limit')
    positive('termination','stalled_seconds','reverse_seconds','stopped_speed','checkpoint_distance','cone_collision_radius')
    positive('control','throttle_acceleration_scale','brake_acceleration_scale')
    positive('evaluation','episodes')
    positive('visualization','draw_every_n_steps','max_segments','life_time','thickness','height')
    for key in ('draw_every_n_steps','max_segments'):
        if type(c['visualization'][key]) is not int:
            raise ValueError('visualization.%s must be an integer' % key)
    for key in ('enabled','show_control_points','show_full_path','show_mpc_prediction'):
        if type(c['visualization'][key]) is not bool:
            raise ValueError('visualization.%s must be true or false' % key)
    for key in ('path_color','full_path_color','control_point_color','prediction_color'):
        color=c['visualization'][key]
        if not isinstance(color,list) or len(color)!=3 or any(type(v) is not int or not 0<=v<=255 for v in color):
            raise ValueError('visualization.%s must contain three RGB integers in [0,255]' % key)
    if not 0 < c['ppo']['gamma'] <= 1 or not 0 <= c['ppo']['gae_lambda'] <= 1:
        raise ValueError('Invalid PPO discount or GAE lambda')
    if c['ppo']['ent_coef'] < 0 or c['ppo']['vf_coef'] < 0 or not 0 < c['ppo']['clip_range'] < 1:
        raise ValueError('Invalid PPO loss weights or clipping range')
    for key in ('target_kl','clip_range_vf'):
        if c['ppo'][key] is not None and c['ppo'][key] <= 0:
            raise ValueError('ppo.%s must be positive or null' % key)
    for section,keys in {'training':['from_scratch'], 'ppo':['normalize_advantage','use_sde'],
                          'policy':['shared_lstm','enable_critic_lstm'],
                          'environment':['reuse_world','random_start','weather_randomization']}.items():
        for key in keys:
            if type(c[section][key]) is not bool:
                raise ValueError('%s.%s must be true or false' % (section,key))
    if type(c['training']['seed']) is not int or c['training']['seed'] < 0:
        raise ValueError('training.seed must be a nonnegative integer')
    if type(c['environment']['port']) is not int or not 1 <= c['environment']['port'] <= 65535:
        raise ValueError('environment.port must be an integer in [1,65535]')
    if c['policy']['name'] != 'MlpLstmPolicy':
        raise ValueError('This environment uses policy.name: MlpLstmPolicy')
    for key in ('actor_layers','critic_layers'):
        layers=c['policy'][key]
        if not isinstance(layers,list) or any(type(v) is not int or v < 1 for v in layers):
            raise ValueError('Invalid policy.'+key)
    if c['mpc']['speed_min'] >= c['mpc']['speed_max']:
        raise ValueError('Invalid MPC speed limits')
    if not 0 < c['perception']['fov'] < 180:
        raise ValueError('Camera FOV must be in (0,180)')
    for section, keys in {'training': ['steps', 'checkpoint_freq'], 'ppo': ['n_steps','batch_size','n_epochs'],
                          'perception': ['width','height','cone_count'], 'policy': ['lstm_hidden_size','n_lstm_layers']}.items():
        for key in keys:
            if type(c[section][key]) is not int or c[section][key] < 1:
                raise ValueError('%s.%s must be a positive integer' % (section, key))
    if c['ppo']['n_steps'] < 2 or c['ppo']['batch_size'] < 2:
        raise ValueError('PPO n_steps and batch_size must be >= 2')
    if c['environment']['fps'] not in (10, 20, 30):
        raise ValueError('environment.fps must be 10, 20 or 30')
    if c['environment']['observation'] not in ('vision', 'truth'):
        raise ValueError('environment.observation must be vision or truth')
    if not 0 <= c['environment']['dropout'] <= 1 or c['environment']['position_noise'] < 0:
        raise ValueError('Invalid detection noise/dropout')
    if not 0 <= c['action']['speed_min'] <= c['action']['speed_max'] <= c['mpc']['speed_max']:
        raise ValueError('Require 0 <= action.speed_min <= action.speed_max <= mpc.speed_max')
    if c['mpc']['acceleration_min'] >= 0 or c['mpc']['acceleration_max'] <= 0:
        raise ValueError('MPC acceleration limits must bracket zero')
    for key, size in [('state_weights',4),('input_weights',2),('change_weights',2)]:
        values=c['mpc'][key]
        if not isinstance(values,list) or len(values)!=size or any(v<0 for v in values):
            raise ValueError('Invalid mpc.'+key)
    for key in ('x1_range','x2_range'):
        v=c['action'][key]
        if len(v)!=2 or not 0<v[0]<v[1]:
            raise ValueError('Invalid action.'+key)
    if c['action']['x1_range'][1] >= c['action']['x2_range'][0]:
        raise ValueError('First path point must precede the second')
    if c['action']['reference_sampling'] not in ('arc_length','legacy_x'):
        raise ValueError('action.reference_sampling must be arc_length or legacy_x')
    if type(c['action']['curve_samples']) is not int or c['action']['curve_samples']<33:
        raise ValueError('action.curve_samples must be an integer >= 33')
    t=c['track']
    if c['map']['kind']=='stadium':
        if t['length']<=2*math.pi*t['radius'] or not 0<t['width']<2*t['radius']:
            raise ValueError('Invalid stadium dimensions')
        straight=(t['length']-2*math.pi*t['radius'])/2
        if straight+2*t['radius']+t['width']>176 or 2*t['radius']+t['width']>106:
            raise ValueError('Track must fit the 180 x 110 m training pad')
    elif c['map']['kind']!='spline':
        raise ValueError('Unsupported map kind')
    return c


def _read_config(path=None):
    base=yaml.safe_load(DEFAULT_CONFIG.read_text(encoding='utf-8'))
    if not isinstance(base,dict) or not isinstance(base.get('map'),dict) or 'path' not in base['map']:
        raise ValueError('Default configuration requires map.path')
    base['map'],base['track']=read_map_definition(base['map']['path'],PROJECT_ROOT)
    selected=project_path(path) if path is not None else DEFAULT_CONFIG
    overrides={}
    if selected.resolve()!=DEFAULT_CONFIG.resolve():
        overrides=yaml.safe_load(selected.read_text(encoding='utf-8'))
        if not isinstance(overrides,dict):
            raise ValueError('Configuration must be a YAML mapping')
        _merge(base,overrides)
    map_settings,geometry=read_map_definition(base['map']['path'],PROJECT_ROOT)
    if 'track' in overrides and base['track']!=geometry:
        raise ValueError('Edit geometry in maps/<map>/map.yaml, rather than overriding track in the training YAML')
    base['map'],base['track']=map_settings,geometry
    if not isinstance(base,dict):
        raise ValueError('Configuration must be a YAML mapping')
    try:
        return validate_config(base)
    except (TypeError, KeyError) as error:
        raise ValueError('Invalid YAML value type: '+str(error)) from error


def load_config(path=None):
    try:
        return _read_config(path)
    except yaml.YAMLError as error:
        raise ValueError('Invalid YAML syntax: '+str(error)) from error


def defaults(section):
    return deepcopy(load_config()[section])


def save_config(path, settings):
    Path(path).write_text(yaml.safe_dump(settings,allow_unicode=True,sort_keys=False),encoding='utf-8')
