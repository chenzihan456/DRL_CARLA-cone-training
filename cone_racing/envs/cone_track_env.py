"""CARLA cone circuit: vision -> recurrent PPO path -> bicycle MPC."""
from dataclasses import dataclass, field
import math
import queue
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from cone_racing.tracks.cone_track import build_scene, spawn_cones
from cone_racing.tracks.map_catalog import create_track
from cone_racing.perception.cone_detector import ConeDetector, ConeMemory, pack_cones
from cone_racing.envs.cone_mpc import ConeMPC, action_path
from cone_racing.settings import defaults
from cone_racing.visualization import draw_planning_overlay,world_control_points,world_full_curve

_ENV=defaults('environment')


@dataclass
class EnvConfig:
    host: str = _ENV['host']
    port: int = _ENV['port']
    observation: str = _ENV['observation']
    reuse_world: bool = _ENV['reuse_world']
    dt: float = 1/_ENV['fps']
    max_seconds: float = _ENV['max_seconds']
    random_start: bool = _ENV['random_start']
    weather_randomization: bool = _ENV['weather_randomization']
    dropout: float = _ENV['dropout']
    position_noise: float = _ENV['position_noise']
    vehicle: str = _ENV['vehicle']
    rpc_timeout: float = _ENV['rpc_timeout']
    sensor_timeout: float = _ENV['sensor_timeout']
    settle_seconds: float = _ENV['settle_seconds']
    spawn_lateral_noise: float = _ENV['spawn_lateral_noise']
    map: dict = field(default_factory=lambda:defaults('map'))
    track: dict = field(default_factory=lambda:defaults('track'))
    perception: dict = field(default_factory=lambda:defaults('perception'))
    action: dict = field(default_factory=lambda:defaults('action'))
    mpc: dict = field(default_factory=lambda:defaults('mpc'))
    reward: dict = field(default_factory=lambda:defaults('reward'))
    termination: dict = field(default_factory=lambda:defaults('termination'))
    control: dict = field(default_factory=lambda:defaults('control'))
    visualization: dict = field(default_factory=lambda:defaults('visualization'))


class ConeTrackEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 20}

    def __init__(self, config=None):
        import carla
        self.carla = carla
        self.config = config or EnvConfig()
        c = self.config
        if c.observation not in ('vision', 'truth'):
            raise ValueError('observation must be vision or truth')
        if not 0.02 <= c.dt <= 0.1 or not 0 <= c.dropout <= 1 or c.position_noise < 0 or c.max_seconds <= 0:
            raise ValueError('dt must be in [0.02,0.1], dropout in [0,1], noise >= 0, max_seconds > 0')
        self.metadata = dict(type(self).metadata, render_fps=round(1/c.dt))
        self.render_mode = 'rgb_array'
        self.track = create_track(c.map,c.track)
        self.action_space = spaces.Box(-1, 1, (5,), np.float32)
        # 24 * (x,y,confidence,valid), 4 ego states, 5 previous actions.
        self.observation_space = spaces.Box(-1, 1, (4*c.perception['cone_count']+9,), np.float32)
        self.actors, self.vehicle_actors = [], []
        self.world, self.old_settings = None, None
        self.player = None
        self.closed = False
        self.last_image = None
        self.detector = ConeDetector(**{k:c.perception[k] for k in
            ('width','height','fov','max_range','hsv_lower','hsv_upper')})
        self.client = carla.Client(c.host, c.port)
        self.client.set_timeout(c.rpc_timeout)
        try:
            self.world = build_scene(self.client, self.track, c.reuse_world)
            self.old_settings = self.world.get_settings()
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = c.dt
            settings.no_rendering_mode = False
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
            settings.max_substeps = 10
            self.world.apply_settings(settings)
            self.world.set_weather(carla.WeatherParameters.ClearNoon)
            self.actors = spawn_cones(self.world, self.track)
            self.world.tick()
            self.world.get_spectator().set_transform(carla.Transform(
                carla.Location(x=0, y=0, z=60), carla.Rotation(pitch=-90, yaw=90)))
        except Exception:
            self.close()
            raise

    def _destroy_vehicle(self):
        for actor in reversed(self.vehicle_actors):
            if actor.is_alive:
                if actor.type_id.startswith('sensor.'):
                    actor.stop()
                actor.destroy()
        self.vehicle_actors = []
        self.player = None

    @staticmethod
    def _enqueue(q, value):
        try:
            q.put_nowait(value)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            q.put_nowait(value)

    def _sensor(self, name, transform, attributes, q):
        bp = self.world.get_blueprint_library().find(name)
        for key, value in attributes.items():
            bp.set_attribute(key, str(value))
        actor = self.world.spawn_actor(bp, transform, attach_to=self.player)
        self.vehicle_actors.append(actor)
        actor.listen(lambda value: self._enqueue(q, value))
        return actor

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._destroy_vehicle()
        carla, c = self.carla, self.config
        options = options or {}
        self.start_s = float(options.get('start_s', self.np_random.uniform(0, self.track.config.length) if c.random_start else 0)) % self.track.config.length
        xy, yaw = self.track.pose(self.start_s)
        lateral = float(options.get('lateral', self.np_random.uniform(-c.spawn_lateral_noise, c.spawn_lateral_noise) if c.random_start else 0))
        xy += lateral*np.array([-np.sin(yaw), np.cos(yaw)])
        bp = self.world.get_blueprint_library().find(c.vehicle)
        bp.set_attribute('role_name', 'cone_ppo')
        self.player = self.world.try_spawn_actor(bp, carla.Transform(
            carla.Location(x=float(xy[0]), y=float(xy[1]), z=0.6),
            carla.Rotation(yaw=float(np.degrees(yaw)))))
        if self.player is None:
            raise RuntimeError('Vehicle spawn failed on training pad')
        self.vehicle_actors.append(self.player)
        self.player.apply_control(carla.VehicleControl(brake=1))
        for _ in range(round(c.settle_seconds/c.dt)):
            self.world.tick()
        if self.player.get_location().z < -0.3:
            raise RuntimeError('No supporting ground under the spawn position')
        if c.weather_randomization:
            weather = self.world.get_weather()
            weather.sun_altitude_angle = float(self.np_random.uniform(30, 80))
            weather.cloudiness = float(self.np_random.uniform(0, 60))
            self.world.set_weather(weather)
        self.rgb_queue, self.depth_queue, self.collision_queue = queue.Queue(16), queue.Queue(16), queue.Queue(128)
        pc=c.perception
        self.camera_transform = carla.Transform(carla.Location(x=pc['camera_x'], z=pc['camera_z']), carla.Rotation(pitch=pc['camera_pitch']))
        camera_args = {'image_size_x': pc['width'], 'image_size_y': pc['height'], 'fov': pc['fov'], 'sensor_tick': 0}
        self.rgb = self._sensor('sensor.camera.rgb', self.camera_transform, camera_args, self.rgb_queue)
        self.depth = self._sensor('sensor.camera.depth', self.camera_transform, camera_args, self.depth_queue)
        self._sensor('sensor.other.collision', carla.Transform(), {}, self.collision_queue)
        wheels = self.player.get_physics_control().wheels
        wheelbase = abs((wheels[0].position.x+wheels[1].position.x-wheels[2].position.x-wheels[3].position.x)/200)
        self.mpc = ConeMPC(wheelbase=wheelbase, dt=c.dt, horizon=round(c.mpc['horizon_seconds']/c.dt), config=c.mpc)
        self.memory = ConeMemory(ttl=pc['memory_seconds'], max_range=pc['max_range'])
        self.prev_action = np.zeros(5, np.float32)
        self.last_control = np.zeros(2)
        self.steps = self.stationary_steps = self.reverse_steps = self.solver_failures = 0
        self.travel = self.progress = self.max_progress = 0.0
        self.next_checkpoint = c.termination['checkpoint_distance']
        self.last_s = self.track.project(xy)[0]
        self.ended = False
        self.player.apply_control(carla.VehicleControl())
        self._capture()
        return self._observation(), self._info('running', 'not_run')

    @staticmethod
    def _frame(q, frame, timeout=10):
        deadline = time.monotonic()+timeout
        while True:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Sensor did not produce CARLA frame %d' % frame)
            try:
                data = q.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError('Sensor did not produce CARLA frame %d' % frame)
            if data.frame == frame:
                return data
            if data.frame > frame:
                raise RuntimeError('Another client advanced the synchronous CARLA world')

    def _capture(self):
        frame = self.world.tick()
        rgb, depth = self._frame(self.rgb_queue, frame, self.config.sensor_timeout), self._frame(self.depth_queue, frame, self.config.sensor_timeout)
        self.last_image = np.frombuffer(rgb.raw_data, np.uint8).reshape(rgb.height, rgb.width, 4).copy()
        depth_image = np.frombuffer(depth.raw_data, np.uint8).reshape(depth.height, depth.width, 4)
        self.snapshot = self.world.get_snapshot()
        # Sensor transforms belong to this frame, not a later live actor query.
        self.ego_transform = self.player.get_transform()
        self.raw_detections = self.detector.detect(self.last_image, depth_image, self.camera_transform.get_matrix())
        self.detections = self.memory.update(self.raw_detections, self.ego_transform.get_matrix(), self.snapshot.timestamp.elapsed_seconds)

    def _state(self):
        transform = self.player.get_transform()
        v, angular = self.player.get_velocity(), self.player.get_angular_velocity()
        yaw = math.radians(transform.rotation.yaw)
        forward = v.x*np.cos(yaw)+v.y*np.sin(yaw)
        lateral = -v.x*np.sin(yaw)+v.y*np.cos(yaw)
        return transform, yaw, float(forward), float(lateral), math.radians(angular.z)

    def _truth_detections(self):
        matrix = np.asarray(self.ego_transform.get_inverse_matrix())
        points = np.column_stack((self.track.cones, np.zeros(len(self.track.cones)), np.ones(len(self.track.cones))))
        local = (matrix @ points.T).T
        pc=self.config.perception
        visible = (local[:, 0] > 0.5) & (np.abs(np.arctan2(local[:, 1], local[:, 0])) < np.radians(pc['fov']/2)) & (np.linalg.norm(local[:, :2], axis=1) < pc['max_range'])
        return np.column_stack((local[visible, :2], np.ones(visible.sum()))).astype(np.float32)

    def _observation(self):
        rows = self.detections.copy() if self.config.observation == 'vision' else self._truth_detections()
        if len(rows):
            rows = rows[self.np_random.random(len(rows)) >= self.config.dropout]
            rows[:, :2] += self.np_random.normal(0, self.config.position_noise, (len(rows), 2))
        self.policy_detections = rows
        _, _, forward, lateral, angular = self._state()
        pc=self.config.perception
        ego = np.clip([forward/pc['speed_scale'], lateral/pc['lateral_speed_scale'], angular/pc['yaw_rate_scale'], self.player.get_control().steer], -1, 1)
        return np.concatenate((pack_cones(rows, pc['cone_count'], pc['max_range']), ego, self.prev_action)).astype(np.float32)

    def _reference(self, action, state):
        transform, yaw, speed, _, _ = state
        local = action_path(action, speed, horizon=self.mpc.horizon, dt=self.config.dt, config=self.config.action)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        local[:, :2] = local[:, :2] @ rotation.T + [transform.location.x, transform.location.y]
        local[:, 3] += yaw
        return local

    def step(self, action):
        if self.ended:
            raise RuntimeError('Call reset() after episode termination')
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (5,) or not np.isfinite(action).all():
            raise ValueError('Expected five finite action values')
        action = np.clip(action, -1, 1)
        state = self._state()
        transform, yaw, speed, _, _ = state
        reference = self._reference(action, state)
        command, status = self.mpc.solve(np.array([transform.location.x, transform.location.y, speed, yaw]), reference)
        acceleration, steering = command
        failed = status not in ('optimal', 'optimal_inaccurate')
        self.solver_failures += int(failed)
        visual=dict(self.config.visualization)
        if visual['enabled'] and self.steps % visual['draw_every_n_steps']==0:
            visual['life_time']=min(visual['life_time'],self.config.dt*visual['draw_every_n_steps'])
            points=world_control_points(action,[transform.location.x,transform.location.y],yaw,self.config.action)
            prediction=self.mpc.z.value[:2].T if not failed and self.mpc.z.value is not None else None
            full_path=world_full_curve(action,[transform.location.x,transform.location.y],yaw,self.config.action) if visual['show_full_path'] else None
            draw_planning_overlay(self.world.debug,self.carla,reference[:,:2],points,prediction,
                                  transform.location.z,visual,full_path=full_path)
        # Match the real vehicle steering limit, rather than the original fixed 35 deg.
        max_angle = max(w.max_steer_angle for w in self.player.get_physics_control().wheels)
        steer = np.clip(steering / max(math.radians(max_angle), 0.1), -1, 1)
        cc=self.config.control
        throttle = np.clip(cc['throttle_offset'] + acceleration/cc['throttle_acceleration_scale'], 0, 1) if acceleration > 0 else 0
        brake = np.clip(-acceleration/cc['brake_acceleration_scale'], 0, 1) if acceleration <= 0 else 0
        self.player.apply_control(self.carla.VehicleControl(throttle=float(throttle), steer=float(steer), brake=float(brake)))
        self._capture()
        self.steps += 1
        t, yaw, speed, _, _ = self._state()
        point = np.array([t.location.x, t.location.y])
        s, error, tangent = self.track.project(point)
        delta = self.track.delta(s, self.last_s)
        # A one-tick discontinuity cannot award an entire lap.
        if abs(delta) > max(2, abs(speed)*self.config.dt*3):
            delta = 0.0
        self.last_s = s
        self.progress += delta
        self.travel += max(0, delta)
        self.max_progress = max(self.max_progress, self.progress)
        if self.progress >= self.next_checkpoint:
            self.next_checkpoint += self.config.termination['checkpoint_distance']
        tc=self.config.termination
        self.stationary_steps = self.stationary_steps+1 if abs(speed) < tc['stopped_speed'] else 0
        self.reverse_steps = self.reverse_steps+1 if speed < -tc['stopped_speed'] or delta < tc['reverse_delta'] else 0
        angle_error = (yaw-tangent+np.pi) % (2*np.pi)-np.pi
        collision = not self.collision_queue.empty()
        # All 4 body corners must stay in the corridor, not just the CG.
        bbox = self.player.bounding_box
        corners = bbox.get_world_vertices(t)
        out = any(abs(self.track.project(np.array([p.x, p.y]))[1]) > self.track.config.width/2 for p in corners)
        # Circle-vs-oriented-box cone checks supplement possibly missed sensor events.
        inverse = np.asarray(t.get_inverse_matrix())
        nearby = self.track.cones[np.linalg.norm(self.track.cones-point, axis=1) < 5]
        local = (inverse @ np.column_stack((nearby, np.zeros(len(nearby)), np.ones(len(nearby)))).T).T
        offset = np.abs(local[:, :2]-[bbox.location.x, bbox.location.y])-[bbox.extent.x, bbox.extent.y]
        cone_collision = bool(np.any(np.linalg.norm(np.maximum(offset, 0), axis=1) < tc['cone_collision_radius']))
        reason = 'running'
        if collision or cone_collision:
            reason = 'collision'
        elif out or t.location.z < -0.3:
            reason = 'out_of_bounds'
        elif self.stationary_steps*self.config.dt >= tc['stalled_seconds']:
            reason = 'stalled'
        elif self.reverse_steps*self.config.dt >= tc['reverse_seconds']:
            reason = 'reverse'
        elif self.progress >= self.track.config.length and self.next_checkpoint > self.track.config.length:
            reason = 'lap_complete'
        terminated = reason != 'running'
        truncated = not terminated and self.steps*self.config.dt >= self.config.max_seconds
        if truncated:
            reason = 'timeout'
        rw=self.config.reward
        reward = rw['progress']*delta - self.config.dt*(rw['cross_track']*error**2 + rw['heading']*angle_error**2 + rw['time'])
        reward -= rw['control_change']*float(np.sum((command-self.last_control)**2)) + rw['solver_failure']*int(failed)
        reward += rw.get(reason, 0)
        self.last_control = command
        self.prev_action = action.copy()
        self.ended = terminated or truncated
        obs = self._observation()
        info = self._info(reason, status)
        info.update(cross_track_error=float(error), heading_error=float(angle_error), cone_collision=cone_collision,
                    x=float(point[0]), y=float(point[1]), speed=float(speed))
        return obs, float(reward), terminated, truncated, info

    def _info(self, reason, status):
        # Ground truth is diagnostic only; PPO consumes the observation array.
        truth = self._truth_detections()
        errors = []
        if len(truth) and len(self.raw_detections):
            distances = np.linalg.norm(self.raw_detections[:, None, :2]-truth[None, :, :2], axis=2)
            # Greedy one-to-one matches; reject gross false positives (>1 m).
            for _ in range(min(distances.shape)):
                i, j = np.unravel_index(np.argmin(distances), distances.shape)
                if distances[i, j] > 1:
                    break
                errors.append(float(distances[i, j]))
                distances[i, :], distances[:, j] = np.inf, np.inf
        return dict(end_reason=reason, is_success=reason == 'lap_complete', progress_m=float(self.progress),
                    solver_status=status, solver_failures=self.solver_failures,
                    solver_failure_rate=self.solver_failures/max(1, self.steps),
                    detected_cones=len(self.raw_detections), visible_truth_cones=len(truth),
                    matched_cones=len(errors), cone_position_error_m=float(np.mean(errors)) if errors else None,
                    observation_mode=self.config.observation,
                    map_id=self.config.map['id'])

    def render(self):
        if self.last_image is None:
            return None
        import cv2
        result = self.last_image[:, :, :3].copy()
        for x, y, w, h in self.detector.boxes:
            cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 1)
        return result[:, :, ::-1].copy()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._destroy_vehicle()
        for actor in self.actors:
            if actor.is_alive:
                actor.destroy()
        self.actors = []
        if self.world is not None and self.old_settings is not None:
            self.world.apply_settings(self.old_settings)
