"""Elite v5 starts strafing before entering the opponent's close engagement zone."""
import numpy as np

from robomaster2D.envs.src.agents.elite_v2_enemy import My_Agent as EliteV2
from robomaster2D.envs.src.agents.elite_v4_enemy import My_Agent as EliteV4


class My_Agent(EliteV4):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_v5_enemy'

    def _choose_motion(self, state, robot_id, target_id, velocity, desired, mode, threats):
        robot = state.robots[robot_id]
        target = state.robots[target_id].center
        delta = target - robot.center
        distance = max(np.linalg.norm(delta), 1)
        if mode != 'escape' and distance < 430 and self._clear_line(state, robot.center, target):
            unit = delta / distance
            tangent = np.array([-unit[1], unit[0]])
            radial = np.clip((distance - 350) / 45, -1, 1) * 10
            sign = self.orbit[robot_id]
            if self._clearance(state, robot_id, robot.center + 3 * velocity + 45 * sign * tangent) < 0:
                sign *= -1
                self.orbit[robot_id] = sign
            desired = radial * unit + sign * 11 * tangent
            # Use the collision planner without its combat penalty for leaving 240 cm.
            return EliteV2._choose_motion(self, state, robot_id, target_id, velocity, desired,
                                          'approach', threats)
        return super()._choose_motion(state, robot_id, target_id, velocity, desired, mode, threats)
