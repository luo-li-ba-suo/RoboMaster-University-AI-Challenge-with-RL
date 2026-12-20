"""Elite v9 tracks enemy motion before either side loses a robot."""
from collections import deque

import numpy as np

from robomaster2D.envs.src.agents.elite_v8_enemy import My_Agent as EliteV8


class My_Agent(EliteV8):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_v9_enemy'

    def reset(self):
        super().reset()
        self.tracks = {j: deque(maxlen=13) for j in self.enemy_ids}

    def decode_actions(self, game_state, actions=None):
        # Sample once per team step, even if both robots select the same target.
        for j, track in self.tracks.items():
            track.append(game_state.robots[j].center.copy())
        return super().decode_actions(game_state, actions)

    def _lead_velocity(self, target_id, velocity):
        track = self.tracks[target_id]
        if self.solo_tracks or len(track) < 9:
            return super()._lead_velocity(target_id, velocity)
        positions = np.asarray(track)
        speeds = np.diff(positions, axis=0)
        acceleration = np.diff(speeds, axis=0)
        turning = np.where(np.abs(speeds[1:]) > 7, 0, speeds[1:] + 1.8 * acceleration)

        # Compare completed three-step forecasts on each axis. At a typical
        # 350 cm engagement the existing lead calculation uses 2.6 steps.
        actual = positions[5:] - positions[2:-3]
        linear_error = np.abs(actual - 2.6 * speeds[1:-3])
        turn_error = np.abs(actual - 2.6 * turning[:-3])
        # Require repeated, substantial improvements before switching models.
        better = np.sum(linear_error - turn_error > 6, axis=0)
        worse = np.sum(turn_error - linear_error > 6, axis=0)
        return np.where(better - worse >= 4, turning[-1], velocity)
