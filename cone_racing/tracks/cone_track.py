"""A 300 m stadium circuit. CARLA coordinates: x forward, y right."""
from dataclasses import dataclass
import math
import numpy as np
from cone_racing.settings import defaults, PROJECT_ROOT

_TRACK=defaults('track')


@dataclass
class TrackConfig:
    length: float = _TRACK['length']
    radius: float = _TRACK['radius']
    width: float = _TRACK['width']
    straight_spacing: float = _TRACK['straight_spacing']
    bend_spacing: float = _TRACK['bend_spacing']


class ConeTrack:
    def __init__(self, config=None):
        self.config = config or TrackConfig()
        c = self.config
        self.straight = (c.length - 2 * math.pi * c.radius) / 2
        if self.straight <= 0 or not 0 < c.width < 2 * c.radius:
            raise ValueError("Invalid stadium dimensions")
        self.cones = self._cones()
        self.samples_s = np.arange(0, c.length, 0.1)
        self.samples = self.pose(self.samples_s)[0]

    def pose(self, s):
        """Analytic centerline and tangent; start is the middle of a straight."""
        scalar = np.ndim(s) == 0
        q = np.atleast_1d(np.asarray(s, dtype=float))
        q = (q + self.straight / 2) % self.config.length
        l, r = self.straight, self.config.radius
        xy = np.empty((len(q), 2))
        yaw = np.empty(len(q))
        a = q < l
        xy[a] = np.column_stack((q[a] - l / 2, np.full(a.sum(), -r)))
        yaw[a] = 0
        a = (q >= l) & (q < l + np.pi * r)
        t = (q[a] - l) / r - np.pi / 2
        xy[a] = np.column_stack((l / 2 + r * np.cos(t), r * np.sin(t)))
        yaw[a] = t + np.pi / 2
        a = (q >= l + np.pi * r) & (q < 2 * l + np.pi * r)
        u = q[a] - l - np.pi * r
        xy[a] = np.column_stack((l / 2 - u, np.full(a.sum(), r)))
        yaw[a] = np.pi
        a = q >= 2 * l + np.pi * r
        t = (q[a] - 2 * l - np.pi * r) / r + np.pi / 2
        xy[a] = np.column_stack((-l / 2 + r * np.cos(t), r * np.sin(t)))
        yaw[a] = t + np.pi / 2
        return (xy[0], float(yaw[0])) if scalar else (xy, yaw)

    def _cones(self):
        c, l = self.config, self.straight
        pieces = [(l, c.straight_spacing), (np.pi * c.radius, c.bend_spacing)] * 2
        positions, offset = [], 0.0
        for length, spacing in pieces:
            n = int(np.ceil(length / spacing))
            s = offset + np.arange(n) * length / n - l / 2
            xy, yaw = self.pose(s)
            normal = np.column_stack((-np.sin(yaw), np.cos(yaw)))
            for side in (-1, 1):
                positions.extend(xy + side * c.width / 2 * normal)
            offset += length
        return np.asarray(positions)

    def project(self, point):
        # Nearest sampled segment, followed by a continuous segment projection.
        i = int(np.argmin(np.sum((self.samples - point) ** 2, axis=1)))
        candidates = np.array([(i - 1) % len(self.samples), i])
        a = self.samples[candidates]
        b = self.samples[(candidates + 1) % len(self.samples)]
        d = b - a
        t = np.clip(np.sum((point - a) * d, axis=1) / np.sum(d * d, axis=1), 0, 1)
        foot = a + t[:, None] * d
        j = int(np.argmin(np.sum((point - foot) ** 2, axis=1)))
        s = (self.samples_s[candidates[j]] + t[j] * 0.1) % self.config.length
        _, yaw = self.pose(s)
        error = np.dot(point - foot[j], [-np.sin(yaw), np.cos(yaw)])
        return float(s), float(error), yaw

    def delta(self, s, previous):
        return (s - previous + self.config.length / 2) % self.config.length - self.config.length / 2


def flat_opendrive():
    """Shared 180 x 110 m ground asset, managed alongside the map definitions."""
    return (PROJECT_ROOT/'maps/common/training_pad.xodr').read_text(encoding='utf-8')


def build_scene(client, track, reuse=False):
    import carla
    if reuse:
        world = client.get_world()
        if "TrainingPad" not in world.get_map().to_opendrive():
            raise RuntimeError("--reuse-world requires the generated ConeTrainingPad")
    else:
        world = client.generate_opendrive_world(getattr(track,'opendrive_text',None) or flat_opendrive(), carla.OpendriveGenerationParameters(
            vertex_distance=2.0, max_road_length=20.0, wall_height=0.0,
            additional_width=0.0, smooth_junctions=False, enable_mesh_visibility=True))
    return world


def spawn_cones(world, track):
    import carla
    library = world.get_blueprint_library()
    matches = list(library.filter('static.prop.*cone*'))
    if not matches:
        raise RuntimeError("CARLA has no traffic cone blueprint")
    # 0.9.12: trafficcone01 is a barrel, trafficcone02 a white delineator.
    blueprint = next((b for b in matches if b.id == 'static.prop.constructioncone'), matches[0])
    actors = []
    try:
        for x, y in track.cones:
            actor = world.try_spawn_actor(blueprint, carla.Transform(carla.Location(x=float(x), y=float(y), z=0.06)))
            if actor is None:
                raise RuntimeError("Cone spawn failed at %.2f, %.2f" % (x, y))
            actor.set_simulate_physics(False)
            actors.append(actor)
    except Exception:
        for actor in actors:
            actor.destroy()
        raise
    return actors
