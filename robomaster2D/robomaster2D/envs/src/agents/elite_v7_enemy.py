"""Elite v7 coordinates fire when both teammates can engage."""
import numpy as np

from robomaster2D.envs.src.agents.elite_v2_enemy import My_Agent as EliteV2
from robomaster2D.envs.src.agents.elite_v6_enemy import My_Agent as EliteV6


class My_Agent(EliteV6):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_v7_enemy'

    def _lane(self, state, i, j):
        start, end = state.robots[i].center, state.robots[j].center
        return (np.linalg.norm(end - start) <= 395 and self._clear_line(state, start, end)
                and self._friendly_lane_clear(state, i, j))

    def _target(self, state, robot_id, enemies):
        target = super()._target(state, robot_id, enemies)
        friend = state.robots[robot_id].friend
        if friend is None or state.robots[friend].hp <= 0 or len(enemies) < 2:
            return target
        partner_target = state.robots[friend].aimed_enemy
        if partner_target not in enemies or target == partner_target:
            return target
        robot = state.robots[robot_id]
        if not (self._lane(state, friend, partner_target)
                and self._lane(state, robot_id, partner_target)):
            return target
        # Keep a usable lock unless the original lane is lost.
        if not self._lane(state, robot_id, target):
            return partner_target
        if robot.aimed_enemy != target and state.robots[partner_target].hp + 60 <= state.robots[target].hp:
            return partner_target
        return target

    def _strafe_sign(self, robot_id, target_id):
        # Offset reversals so the pair does not stop strafing at the same time.
        return 1 if (self.frame + 2 * (robot_id % 2)) % 8 < 4 else -1

    def _choose_motion(self, state, robot_id, target_id, velocity, desired, mode, threats):
        robot = state.robots[robot_id]
        target = state.robots[target_id]
        friend = robot.friend
        if mode != 'escape' and self._lane(state, robot_id, target_id):
            # While a teammate has a clear shot, let the healthier ally press forward.
            delta = target.center - robot.center
            distance = max(np.linalg.norm(delta), 1)
            unit = delta / distance
            tangent = np.array([-unit[1], unit[0]])
            radius = 350
            if (friend is not None and state.robots[friend].hp > 0
                    and self._lane(state, friend, target_id)):
                radius = 385 if robot.hp < state.robots[friend].hp else 325
            sign = self._strafe_sign(robot_id, target_id)
            desired = np.clip((distance - radius) / 35, -1, 1) * 10 * unit + 11 * sign * tangent
            # Use the collision planner without its default 240 cm combat preference.
            return EliteV2._choose_motion(self, state, robot_id, target_id, velocity, desired,
                                          'approach', threats)
        return super()._choose_motion(state, robot_id, target_id, velocity, desired, mode, threats)
