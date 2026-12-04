"""Cheap rolling posture preferences; physical acceptance stays in the solver.

The whole pose of a future requirement is selected. Per-axis maxima are never
assembled into an unverified body. This module performs no inverse kinematics.
"""
from dataclasses import dataclass
import math
import numpy as np
from spine import SPEED as SPINE_SPEED

VERSION = 'rolling-posture-1s-v3'
BODY_SPEED = np.r_[SPINE_SPEED, [100., 100.]]
BODY_SCALE = np.array([15., 9., 30., 12., 8., 30., 15., 10., 35., 25., 25.])


@dataclass(frozen=True)
class PolicyConfig:
    horizon_seconds: float = 1.
    maximum_horizon_seconds: float = 2.
    deadband_degrees: float = 1.
    return_tau_seconds: float = .45
    neutral_delay_seconds: float = .12
    preparation_seconds: float = .08
    acceleration_ramp_seconds: float = .25

    def __post_init__(self):
        values = tuple(vars(self).values())
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError('Policy parameters must be positive finite values')
        if self.maximum_horizon_seconds < self.horizon_seconds:
            raise ValueError('Maximum horizon must cover the ordinary horizon')


def effort(q):
    body = np.asarray(q, float)[:11] / BODY_SCALE
    return float(body[:9] @ body[:9] + .15 * (body[9:] @ body[9:]))


def angular_axes(q):
    """Fallback for synthetic cases; real callers supply measured FK totals."""
    return np.asarray(q, float)[:9].reshape(3, 3).sum(axis=0)


def transition_time(delta, speed, acceleration):
    distance = np.abs(delta)
    ramp_distance = speed ** 2 / acceleration
    duration = np.where(distance <= ramp_distance,
                        2 * np.sqrt(distance / acceleration),
                        distance / speed + speed / acceleration)
    return float(duration.max(initial=0.))


def retained_contacts(previous, current):
    """New fingers may join a chord while other fingers keep their same keys."""
    return {digit: pitch for digit, pitch in current.items()
            if previous.get(digit) == pitch}


class RollingPosture:
    """A preference generator with committed, physically accepted state.

    A proposal does not change state. Only accept() commits a body accepted by
    the caller. Both speed and finite-difference acceleration bound each step.
    """
    def __init__(self, times, requirements, config=None, totals=None, directions=None):
        self.times = np.array(times, dtype=float, copy=True)
        self.requirements = np.array(requirements, dtype=float, copy=True)
        if (self.times.ndim != 1 or not len(self.times)
                or self.requirements.shape != (len(self.times), 13)
                or not np.all(np.isfinite(self.times))
                or not np.all(np.isfinite(self.requirements))
                or np.any(np.diff(self.times) <= 0)):
            raise ValueError('Expected finite, increasing times and N x 13 requirements')
        self.config = config or PolicyConfig()
        self.axes = (np.array(totals, float, copy=True) if totals is not None
                     else np.array([angular_axes(q) for q in self.requirements]))
        if self.axes.shape != (len(self.times), 3) or not np.all(np.isfinite(self.axes)):
            raise ValueError('Expected finite N x 3 body axes')
        self.directions = None if directions is None else np.asarray(directions, float).copy()
        if self.directions is not None and (self.directions.shape != (len(self.times),)
                or not np.all(np.isin(self.directions,[-1.,0.,1.]))):
            raise ValueError('Expected one -1/0/1 keyboard demand direction per frame')
        self.costs = np.array([effort(q) for q in self.requirements])
        self.acceleration = BODY_SPEED / self.config.acceleration_ramp_seconds
        self.q = self.requirements[0].copy()
        self.velocity = np.zeros(11)
        self.index = 0
        self.neutral_since = None

    def future_window(self, index):
        end = int(np.searchsorted(self.times, self.times[index]
                                 + self.config.maximum_horizon_seconds, side='right'))
        # Opposite side/turn demands need a timed transition, not an absolute
        # maximum which would choose the wrong direction for half the window.
        direction = self.axes[index].copy()
        task_direction = self.directions[index] if self.directions is not None else 0.
        candidates = [index]
        conflict = None
        for j in range(index + 1, end):
            until = self.times[j] - self.times[index]
            needed = transition_time(self.requirements[j, :11] - self.q[:11],
                                     BODY_SPEED, self.acceleration)
            if until > self.config.horizon_seconds and until > needed + self.config.preparation_seconds:
                continue
            if self.directions is not None:
                opposite = task_direction * self.directions[j] < 0
            else:
                # A small side-lean sign change while turning the same way
                # can be a trade-off, not an opposite keyboard task.
                turning = max(abs(direction[2]),abs(self.axes[j,2])) > self.config.deadband_degrees
                keys = (2,) if turning else (1,)
                opposite = any(abs(direction[k]) > self.config.deadband_degrees
                               and abs(self.axes[j,k]) > self.config.deadband_degrees
                               and direction[k] * self.axes[j,k] < 0 for k in keys)
            if opposite:
                conflict = j
                break
            candidates.append(j)
            if self.directions is not None and not task_direction:
                task_direction = self.directions[j]
            for k in (1, 2):
                if abs(direction[k]) <= self.config.deadband_degrees:
                    direction[k] = self.axes[j, k]
        peak = min(candidates, key=lambda j: (-self.costs[j], self.times[j]))
        return peak, conflict

    def future_peak(self, index):
        return self.future_window(index)[0]

    def propose(self, index, current_feasible=True):
        if index != self.index + 1:
            raise ValueError('Propose exactly the frame after the committed state')
        cfg = self.config
        dt = float(self.times[index] - self.times[self.index])
        peak, conflict = self.future_window(index)
        goal = self.requirements[peak].copy()
        changing_direction = False
        if conflict is not None:
            current_requirement = self.requirements[index]
            return_time = transition_time(current_requirement[:11] - self.q[:11],
                                          BODY_SPEED, self.acceleration)
            next_time = transition_time(self.requirements[conflict, :11] - current_requirement[:11],
                                        BODY_SPEED, self.acceleration)
            if self.times[conflict] - self.times[index] <= return_time + next_time + cfg.preparation_seconds:
                # Move toward the current minimum before changing direction;
                # do not choose a pose of the opposite side while it is still
                # incompatible with the currently held notes.
                goal = current_requirement.copy()
                peak = index
                changing_direction = True
        neutral_floor = False
        if self.directions is not None:
            demand = self.directions[peak]
            heading = self.axes[peak, 2]
            # Positive keyboard demand means reaching right, whose helpful
            # torso heading is negative in the calibrated playing frame.
            # A cheaper opposite turn is not a lower resting posture.
            if ((demand and demand * heading > cfg.deadband_degrees)
                    or (not demand and abs(heading) > cfg.deadband_degrees)):
                goal[:11] = 0.
                neutral_floor = True
        # Elbow circles belong to the current hand targets, never a future
        # chord's elbow plane. The physical solve refits them continuously.
        goal[11:] = self.q[11:]
        delta = goal[:11] - self.q[:11]
        due = float(self.times[peak] - self.times[index])
        travel = transition_time(delta, BODY_SPEED, self.acceleration)
        neutral = np.max(np.abs(goal[:9])) <= cfg.deadband_degrees
        neutral_since = self.neutral_since
        if neutral:
            if neutral_since is None:
                neutral_since = float(self.times[index])
        else:
            neutral_since = None
        smaller = effort(goal) < effort(self.q) - 1e-8
        similar = np.max(np.abs(delta)) <= cfg.deadband_degrees
        at_goal = np.max(np.abs(delta)) <= 1e-8 and np.max(np.abs(self.velocity)) <= 1e-8
        settled_neutral = (neutral_since is not None and
                           self.times[index] - neutral_since >= cfg.neutral_delay_seconds)
        if changing_direction and not similar:
            mode = 'prepare_direction_change'
            remaining = max(dt, self.times[conflict] - self.times[index] - next_time - cfg.preparation_seconds)
            desired_velocity = delta / remaining
        elif current_feasible and (at_goal or (similar and not settled_neutral)):
            mode = 'hold'
            desired_velocity = np.zeros(11)
        elif smaller:
            mode = 'return'
            alpha = -math.expm1(-dt / cfg.return_tau_seconds)
            desired_velocity = alpha * delta / dt
        else:
            mode = 'reach'
            remaining = max(dt, due - cfg.preparation_seconds)
            desired_velocity = delta / remaining
        lower_velocity = np.maximum(-BODY_SPEED, self.velocity - self.acceleration * dt)
        upper_velocity = np.minimum(BODY_SPEED, self.velocity + self.acceleration * dt)
        # Brake before the target. Retargeting can still require a brief stop
        # before reversal; it must not create an instantaneous velocity flip.
        brake = np.sqrt(2 * self.acceleration * np.abs(delta))
        desired_velocity = np.clip(desired_velocity, -brake, brake)
        velocity = np.clip(desired_velocity, lower_velocity, upper_velocity)
        reference = self.q.copy()
        reference[:11] += velocity * dt
        bounds = (self.q[:11] + lower_velocity * dt,
                  self.q[:11] + upper_velocity * dt)
        return reference, bounds, dict(mode=mode, peak_index=peak,
            peak_seconds=float(self.times[peak]), time_to_peak_seconds=due,
            estimated_transition_seconds=travel,
            direction_change_seconds=float(self.times[conflict]) if conflict is not None else None,
            neutral_since=neutral_since, current_feasible=bool(current_feasible),
            upright_floor_applied=neutral_floor,
            preference_only=True,future_common_pose_claimed=False)

    def accept(self, index, q, proposal):
        q = np.asarray(q, float)
        if index != self.index + 1 or q.shape != (13,) or not np.all(np.isfinite(q)):
            raise ValueError('Invalid committed posture')
        dt = float(self.times[index] - self.times[self.index])
        velocity = (q[:11] - self.q[:11]) / dt
        if (np.any(np.abs(velocity) > BODY_SPEED + 1e-5)
                or np.any(np.abs(velocity - self.velocity)
                          > self.acceleration * dt + 1e-5)):
            raise ValueError('Committed posture violates speed or acceleration')
        self.velocity = velocity
        self.q = q.copy()
        self.index = index
        self.neutral_since = proposal['neutral_since']
