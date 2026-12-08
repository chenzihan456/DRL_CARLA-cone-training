"""Reusable convex bicycle MPC for body-frame PPO paths.

All N transitions and the terminal state are constrained. The original
Controller/MPC.py is intentionally left untouched.
"""
import cvxpy as cp
import numpy as np
from cone_racing.settings import defaults


def action_control_points(action, config=None):
    """Decode the same body-frame planning points used by the controller."""
    a = np.clip(np.asarray(action, dtype=float), -1, 1)
    c=config if config is not None else defaults('action')
    x1 = c['x1_range'][0]+(a[1]+1)/2*(c['x1_range'][1]-c['x1_range'][0])
    x2 = c['x2_range'][0]+(a[3]+1)/2*(c['x2_range'][1]-c['x2_range'][0])
    y1, y2 = c['y1_limit']*a[0], c['y2_limit']*a[2]
    target = c['speed_min']+(a[4]+1)/2*(c['speed_max']-c['speed_min'])
    return np.array([[0.,0.],[x1,y1],[x2,y2]]),target


def _curve_at_x(points, distance):
    """Shared Hermite geometry for visualization and controller sampling."""
    x1,y1=points[1]
    x2,y2=points[2]
    # Piecewise cubic Hermite, tangent continuous and initially aligned with ego.
    slopes = [0.0, y2/x2, (y2-y1)/(x2-x1)]
    y = np.empty_like(distance)
    dy = np.empty_like(distance)
    for i, x in enumerate(distance):
        j = 0 if x <= x1 else 1
        xa, xb = ([0, x1] if j == 0 else [x1, x2])
        ya, yb = ([0, y1] if j == 0 else [y1, y2])
        h, t = xb-xa, (x-xa)/(xb-xa)
        m0, m1 = slopes[j], slopes[j+1]
        y[i] = (2*t**3-3*t*t+1)*ya + (t**3-2*t*t+t)*h*m0 + (-2*t**3+3*t*t)*yb + (t**3-t*t)*h*m1
        dy[i] = ((6*t*t-6*t)*ya + (3*t*t-4*t+1)*h*m0 + (-6*t*t+6*t)*yb + (3*t*t-2*t)*h*m1)/h
    return np.column_stack((distance,y,np.arctan(dy)))


def full_action_curve(action,config=None):
    """Full body-frame path through P1 and P2, not just the MPC horizon."""
    c=config if config is not None else defaults('action')
    points,_=action_control_points(action,c)
    # Include both control points exactly, even when they fall between grid samples.
    x=np.unique(np.r_[np.linspace(0,points[2,0],c['curve_samples']),points[:,0]])
    return _curve_at_x(points,x)


def action_path(action, speed, horizon=None, dt=None, config=None):
    """Sample reference positions and velocities at controller timestamps."""
    c=config if config is not None else defaults('action')
    dt=dt if dt is not None else 1/defaults('environment')['fps']
    horizon=horizon if horizon is not None else round(defaults('mpc')['horizon_seconds']/dt)
    points,target=action_control_points(action,c)
    times=np.arange(horizon+1)*dt
    initial=max(0,speed)
    if c['reference_sampling']=='legacy_x':
        velocity=np.minimum(target,initial+c['speed_ramp']*times)
        distance=np.cumsum(velocity*dt)
        distance-=distance[0]
        curve=_curve_at_x(points,np.minimum(distance,points[2,0]))
    else:
        # Ramp both acceleration and deceleration from the measured speed.
        velocity=initial+np.clip(target-initial,-c['speed_ramp']*times,c['speed_ramp']*times)
        distance=np.r_[0,np.cumsum((velocity[:-1]+velocity[1:])*0.5*dt)]
        full=full_action_curve(action,c)
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(full[:,:2],axis=0),axis=1))]
        x=np.interp(distance,arc,full[:,0])
        curve=_curve_at_x(points,x)
        # Continue along the terminal tangent when the time horizon exceeds P2.
        # Do not duplicate P2 while retaining a nonzero reference velocity.
        extra=np.maximum(distance-arc[-1],0)
        terminal_yaw=full[-1,2]
        curve[:,:2]+=extra[:,None]*np.array([np.cos(terminal_yaw),np.sin(terminal_yaw)])
    return np.column_stack((curve[:,:2],velocity,curve[:,2]))


class ConeMPC:
    def __init__(self, wheelbase=2.89, dt=None, horizon=None, config=None):
        c=config if config is not None else defaults('mpc')
        self.config=c
        dt=dt if dt is not None else 1/defaults('environment')['fps']
        horizon=horizon if horizon is not None else round(c['horizon_seconds']/dt)
        self.wheelbase, self.dt, self.horizon = wheelbase, dt, horizon
        n = horizon
        self.z, self.u = cp.Variable((4, n+1)), cp.Variable((2, n))
        self.initial = cp.Parameter(4)
        self.reference = cp.Parameter((4, n+1))
        self.previous = cp.Parameter(2)
        self.As = [cp.Parameter((4, 4)) for _ in range(n)]
        self.Bs = [cp.Parameter((4, 2)) for _ in range(n)]
        self.cs = [cp.Parameter(4) for _ in range(n)]
        constraints = [self.z[:, 0] == self.initial]
        cost = 0
        Q = np.diag(c['state_weights'])
        for k in range(n):
            cost += cp.quad_form(self.z[:, k]-self.reference[:, k], Q)
            cost += cp.quad_form(self.u[:, k], np.diag(c['input_weights']))
            prev = self.previous if k == 0 else self.u[:, k-1]
            cost += cp.quad_form(self.u[:, k]-prev, np.diag(c['change_weights']))
            constraints += [self.z[:, k+1] == self.As[k] @ self.z[:, k] + self.Bs[k] @ self.u[:, k] + self.cs[k],
                            self.u[0, k] >= c['acceleration_min'], self.u[0, k] <= c['acceleration_max'],
                            cp.abs(self.u[1, k]) <= c['steering_limit'],
                            cp.abs(self.u[1, k]-prev[1]) <= c['steering_rate']*dt]
        constraints += [self.z[2, :] >= c['speed_min'], self.z[2, :] <= c['speed_max']]
        cost += cp.quad_form(self.z[:, -1]-self.reference[:, -1], c['terminal_multiplier']*Q)
        self.problem = cp.Problem(cp.Minimize(cost), constraints)
        self.last = np.zeros(2)

    def solve(self, state, reference):
        dt, L = self.dt, self.wheelbase
        self.initial.value = state
        self.reference.value = reference.T
        self.previous.value = self.last
        for k in range(self.horizon):
            v, yaw = reference[k, 2:4]
            delta = self.last[1]
            A = np.eye(4)
            A[0, 2], A[0, 3] = dt*np.cos(yaw), -dt*v*np.sin(yaw)
            A[1, 2], A[1, 3] = dt*np.sin(yaw), dt*v*np.cos(yaw)
            A[3, 2] = dt*np.tan(delta)/L
            B = np.zeros((4, 2))
            B[2, 0], B[3, 1] = dt, dt*max(v, 0.2)/(L*np.cos(delta)**2)
            nominal_u = np.array([0., delta])
            f = reference[k].copy()
            f += dt*np.array([v*np.cos(yaw), v*np.sin(yaw), 0, v*np.tan(delta)/L])
            self.As[k].value, self.Bs[k].value = A, B
            self.cs[k].value = f - A @ reference[k] - B @ nominal_u
        try:
            self.problem.solve(solver=self.config['solver'], warm_start=True, verbose=False)
            status = self.problem.status
        except cp.error.SolverError:
            status = 'solver_error'
        if status in ('optimal', 'optimal_inaccurate') and self.u.value is not None:
            self.last = self.u.value[:, 0].copy()
        else:
            self.last = np.array([self.config['acceleration_min'], 0.])
        return self.last.copy(), status
