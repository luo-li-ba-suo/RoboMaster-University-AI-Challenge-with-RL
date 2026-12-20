"""Elite v8 adjusts target selection and shot lead after a 1v2 begins."""
from collections import deque

import numpy as np

from robomaster2D.envs.src.agents.elite_v7_enemy import My_Agent as EliteV7


class My_Agent(EliteV7):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_v8_enemy'

    def reset(self):
        super().reset()
        self.solo_tracks = {}

    def _outnumbered(self, state, robot_id):
        friend = state.robots[robot_id].friend
        return (friend is not None and state.robots[friend].hp <= 0
                and sum(state.robots[j].hp > 0 for j in self.enemy_ids) == 2)

    def _target(self, state, robot_id, enemies):
        solo = self._outnumbered(state, robot_id)
        if solo or self.solo_tracks:
            # Keep tracking through the resulting duel, never across resets.
            for j in enemies:
                track = self.solo_tracks.setdefault(j, deque(maxlen=3))
                track.append(state.robots[j].center.copy())
        if solo:
            available = [j for j in enemies if self._lane(state, robot_id, j)]
            if available:
                lock = state.robots[robot_id].aimed_enemy
                return min(available, key=lambda j: state.robots[j].hp - 40 * (lock == j))
        return super()._target(state, robot_id, enemies)

    def _lead_velocity(self, target_id, velocity):
        track = self.solo_tracks.get(target_id)
        if not track or len(track) < 3:
            return velocity
        # A strafing target often brakes near peak speed. Avoid extrapolating
        # that component across the entire flight. Otherwise follow the turn.
        acceleration = velocity - (track[1] - track[0])
        return np.where(np.abs(velocity) > 7, 0, velocity + 1.8 * acceleration)
