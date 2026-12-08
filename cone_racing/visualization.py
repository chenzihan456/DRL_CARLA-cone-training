"""Short-lived CARLA planning overlays; no simulation ticks or control changes."""
import numpy as np
from cone_racing.envs.cone_mpc import action_control_points,full_action_curve


def world_control_points(action, position, yaw, action_config):
    points,_=action_control_points(action,action_config)
    rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    return points[1:] @ rotation.T + np.asarray(position)


def world_full_curve(action,position,yaw,action_config):
    curve=full_action_curve(action,action_config)
    rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    return curve[:,:2] @ rotation.T + np.asarray(position)


def draw_planning_overlay(debug, carla_api, reference, control_points, prediction, origin_z, settings, full_path=None):
    """Cyan = MPC reference, magenta = Actor points, green = predicted motion.

    Debug colors avoid the orange cone detector's hue band. Only the actual
    reference horizon is drawn; the control points may extend beyond it.
    """
    if not settings['enabled']:
        return
    z=float(origin_z+settings['height'])
    common=dict(life_time=settings['life_time'],persistent_lines=False)

    def location(point):
        return carla_api.Location(x=float(point[0]),y=float(point[1]),z=z)

    def path(points,color,thickness=None):
        if points is None or len(points)<2:
            return
        points=np.asarray(points)
        if not np.isfinite(points).all():
            return
        indices=np.unique(np.linspace(0,len(points)-1,min(len(points),settings['max_segments']+1)).astype(int))
        for a,b in zip(indices[:-1],indices[1:]):
            if np.linalg.norm(points[b,:2]-points[a,:2])<1e-4:
                continue
            debug.draw_line(location(points[a]),location(points[b]),
                            thickness=thickness or settings['thickness'],color=carla_api.Color(*color),**common)

    if settings['show_full_path']:
        path(full_path,settings['full_path_color'],settings['thickness']*0.5)
    path(reference,settings['path_color'])
    if settings['show_control_points']:
        for point in control_points:
            # DrawDebugPoint is a screen-space square. A small period glyph is
            # round, camera-facing and avoids the oversized square marker.
            debug.draw_string(location(point),'.',draw_shadow=False,
                              color=carla_api.Color(*settings['control_point_color']),**common)
    if settings['show_mpc_prediction']:
        path(prediction,settings['prediction_color'])
