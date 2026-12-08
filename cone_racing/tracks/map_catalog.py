"""Map definitions and assets, with no CARLA connection or settings imports."""
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import yaml


def read_map_definition(path, project_root):
    if not isinstance(path,(str,Path)) or not str(path):
        raise ValueError('map.path must be a map definition file path')
    path=Path(path).expanduser()
    path=(path if path.is_absolute() else Path(project_root)/path).resolve()
    raw=path.read_bytes()
    d=yaml.safe_load(raw.decode('utf-8'))
    allowed={'schema_version','id','name','kind','terrain','geometry','control_points'}
    required_fields={'schema_version','id','name','kind','terrain','geometry'}
    if not isinstance(d,dict) or set(d)-allowed or required_fields-set(d) or d.get('schema_version') != 1:
        raise ValueError('Invalid map definition: '+str(path))
    if not isinstance(d.get('id'),str) or not d['id'] or not isinstance(d.get('name'),str):
        raise ValueError('Map id and name must be nonempty strings')
    if d.get('kind') not in ('stadium','spline'):
        raise ValueError('Map kind must be stadium or spline')
    g=d.get('geometry')
    required={'length','width','straight_spacing','bend_spacing'}
    if not isinstance(g,dict) or required-set(g) or set(g)-(required|{'radius'}):
        raise ValueError('Invalid geometry in '+str(path))
    if d['kind']=='stadium' and 'radius' not in g:
        raise ValueError('A stadium map requires geometry.radius')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in g.values()):
        raise ValueError('Map geometry values must be finite positive numbers')
    points=d.get('control_points',[])
    if d['kind']=='spline':
        if not isinstance(points,list) or len(points)<6 or any(not isinstance(p,list) or len(p)!=2 for p in points):
            raise ValueError('A spline map requires at least six [x,y] control points')
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for p in points for v in p):
            raise ValueError('Spline control points must contain finite coordinates')
    if not isinstance(d['terrain'],str) or not d['terrain']:
        raise ValueError('Map terrain must name an OpenDRIVE file')
    terrain=(path.parent/d['terrain']).resolve()
    terrain_raw=terrain.read_bytes()
    try:
        root=ET.fromstring(terrain_raw)
    except ET.ParseError as error:
        raise ValueError('Invalid OpenDRIVE asset: '+str(terrain)) from error
    if root.tag!='OpenDRIVE' or root.find('road') is None:
        raise ValueError('Map terrain must be an OpenDRIVE road asset')
    geometry=dict(radius=20.0,**g) if 'radius' not in g else dict(g)
    return dict(path=str(path),id=d['id'],name=d['name'],kind=d['kind'],
                opendrive=str(terrain),definition_sha256=hashlib.sha256(raw).hexdigest(),
                opendrive_sha256=hashlib.sha256(terrain_raw).hexdigest(),
                control_points=deepcopy(points)),geometry


def create_track(map_settings, geometry):
    from cone_racing.tracks.cone_track import ConeTrack,TrackConfig
    from cone_racing.tracks.spline_track import SplineConeTrack
    cfg=TrackConfig(**geometry)
    if map_settings['kind']=='stadium':
        track=ConeTrack(cfg)
    elif map_settings['kind']=='spline':
        track=SplineConeTrack(map_settings['control_points'],cfg)
    else:
        raise ValueError('Unsupported map kind: '+map_settings['kind'])
    track.map_id=map_settings['id']
    track.map_name=map_settings['name']
    track.map_kind=map_settings['kind']
    track.source_map=map_settings['path']
    terrain=Path(map_settings['opendrive'])
    track.opendrive_text=terrain.read_text(encoding='utf-8')
    if hashlib.sha256(terrain.read_bytes()).hexdigest()!=map_settings['opendrive_sha256']:
        raise ValueError('Map terrain changed after configuration was loaded')
    return track


def snapshot_map(directory, settings):
    """Self-contained map snapshot, so later asset edits do not erase history."""
    directory=Path(directory)
    m=settings['map']
    definition=dict(schema_version=1,id=m['id'],name=m['name'],kind=m['kind'],
                    terrain='map_terrain.xodr',geometry=deepcopy(settings['track']))
    if m['kind']=='spline':
        definition['control_points']=deepcopy(m['control_points'])
        definition['geometry'].pop('radius',None)
    (directory/'map_definition.yaml').write_text(yaml.safe_dump(definition,allow_unicode=True,sort_keys=False),encoding='utf-8')
    (directory/'map_terrain.xodr').write_bytes(Path(m['opendrive']).read_bytes())
