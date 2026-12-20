"""Elite v10 uses motion history to coordinate evasive strafing and shot lead."""
from collections import deque

import numpy as np

from robomaster2D.envs.src.agents.elite_v9_enemy import My_Agent as EliteV9


class My_Agent(EliteV9):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_enemy'

    def reset(self):
        super().reset()
        self.duel_until = {}
        self.forecasts = {}
        self.windows = {j: deque(maxlen=18) for j in self.enemy_ids}

    def decode_actions(self, game_state, actions=None):
        for j, track in self.windows.items():
            track.append(game_state.robots[j].center.copy())
        self.forecasts.clear()
        return super().decode_actions(game_state, actions)

    @staticmethod
    def _project(track):
        """Compare three-step reversals with straight-line lead on past samples."""
        if len(track) < 18:
            return None
        points = np.asarray(track)
        speeds = np.diff(points, axis=0)
        v = speeds[1:]
        a = np.clip(np.diff(speeds, axis=0), -5, 5)
        displacement = np.zeros_like(v)
        # At the speed limit a strafing target may start braking immediately.
        for _ in range(3):
            a = np.where(np.abs(v) >= 9, -np.sign(v) * 5, a)
            v = np.clip(v + a, -10, 10)
            displacement += v

        # Only score windows whose endpoint is already observed. The last
        # row predicts the next displacement, in v9's 2.6-step lead units.
        actual = points[5:] - points[2:-3]
        error = np.abs(actual - displacement[:-3])
        straight = np.abs(actual - 2.6 * speeds[1:-3])
        # Only commit to a repeating pattern if it also explains the rest
        # of the observed motion. A single sharp turn is not enough.
        reliable = (np.sum(straight > 7, axis=0) >= 9) & (error.max(axis=0) < 3)
        if np.any(reliable):
            return reliable, displacement[-1] / 2.6
        return None

    def _forecast(self, target_id):
        # Once a 1v2 starts, preserve v8's specialized endgame through 1v1.
        if self.solo_tracks:
            return None
        if target_id not in self.forecasts:
            self.forecasts[target_id] = self._project(self.windows[target_id])
        return self.forecasts[target_id]

    def _lead_velocity(self, target_id, velocity):
        baseline = super()._lead_velocity(target_id, velocity)
        forecast = self._forecast(target_id)
        if forecast is None:
            return baseline
        reliable, estimate = forecast
        return np.where(reliable, estimate, baseline)

    def _strafe_sign(self, robot_id, target_id):
        # Break up repeated exchanges with a longer rhythm. Retain it briefly
        # when a turn ends so a single sample cannot toggle it every step.
        if self._forecast(target_id) is not None:
            self.duel_until[robot_id] = self.frame + 14
        if self.frame >= self.duel_until.get(robot_id, 0):
            return super()._strafe_sign(robot_id, target_id)
        phase = (self.frame + 3 * (robot_id % 2)) % 14
        return 1 if phase in (0, 5, 6, 7, 8, 9, 13) else -1

    def _choose_motion(self, state, robot_id, target_id, velocity, desired, mode, threats):
        if self.solo_tracks:
            self.duel_until.clear()
        move = super()._choose_motion(state, robot_id, target_id, velocity, desired, mode, threats)
        # If the three-step planner is holding still, try a one-step lateral
        # move with room on both parts of the simulator's X then Y update.
        if (self.frame >= self.duel_until.get(robot_id, 0) or mode == 'escape'
                or np.any(velocity) or move != (0, 0)):
            return move
        robot = state.robots[robot_id]
        delta = state.robots[target_id].center - robot.center
        normal = delta / max(1, np.linalg.norm(delta))
        best = -np.inf
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                if not (x or y):
                    continue
                step = np.array([x, y]) * robot.speed_acceleration
                clearance = self._clearance(state, robot_id, robot.center + step)
                if clearance < 0 or self._clearance(state, robot_id, robot.center + [step[0], 0]) < 0:
                    continue
                score = min(clearance, 20) + 3 * abs(normal[0] * step[1] - normal[1] * step[0])
                if score > best:
                    best, move = score, (x, y)
        return move
