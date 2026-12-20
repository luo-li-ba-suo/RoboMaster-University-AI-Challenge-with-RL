"""Elite v4 compensates for movement between aiming and bullet release."""
import numpy as np

from robomaster2D.envs.src.agents.elite_v2_enemy import My_Agent as EliteV2
from robomaster2D.envs.src.agents.elite_v3_enemy import My_Agent as EliteV3


class My_Agent(EliteV3):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_v4_enemy'

    def _lead_velocity(self, target_id, velocity):
        return velocity

    def decode_actions(self, game_state, actions=None):
        previous = self.previous.copy()
        enemies = self.enemy_positions
        # Keep v3 movement, replacing its post-aim correction.
        orders = EliteV2.decode_actions(self, game_state, actions)
        self.enemy_positions = {j: game_state.robots[j].center.copy() for j in self.enemy_ids}
        for i, order in zip(self.robot_ids, orders.set):
            robot = game_state.robots[i]
            if robot.hp <= 0 or not order.shoot or robot.cannot_shoot_overheating:
                continue
            target_id = self.last_decisions[i]['target']
            if robot.aimed_enemy != target_id:
                continue
            target = game_state.robots[target_id].center
            delta = target - robot.center
            error = (np.degrees(np.arctan2(delta[1], delta[0])) - robot.angle + 180) % 360 - 180
            if abs(error) > 22:
                order.shoot = 0
                continue
            speed = robot.center - previous.get(i, robot.center)
            motion = self._advance_velocity(speed.astype(float), (order.x, order.y),
                                            robot.speed_acceleration, robot.drag_acceleration, robot.speed_max)
            velocity = self._lead_velocity(target_id, target - enemies.get(target_id, target))
            # Auto-aim precedes movement. The shooter moves once before launch,
            # while the target moves on every tick up to impact.
            flight = max(1, np.ceil((np.linalg.norm(delta) - 25) / robot.bullet_speed))
            lead = delta + velocity * (flight - 0.4) - motion
            cross = delta[0] * lead[1] - delta[1] * lead[0]
            correction = np.degrees(np.arctan2(cross, delta @ lead))
            order.rotate = robot.angle + float(np.clip(correction, -9, 9))
        return orders
