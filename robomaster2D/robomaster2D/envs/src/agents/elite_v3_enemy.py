"""Elite v3: reduce exposure to crossfire and stabilize shots while moving."""
import numpy as np

from robomaster2D.envs.src.agents.elite_v2_enemy import My_Agent as EliteV2


class My_Agent(EliteV2):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_v3_enemy'

    def _choose_motion(self, state, robot_id, target_id, velocity, desired, mode, threats):
        if mode in ('combat', 'withdraw'):
            robot = state.robots[robot_id]
            delta = state.robots[target_id].center - robot.center
            distance = max(np.linalg.norm(delta), 1)
            unit = delta / distance
            tangent = np.array([-unit[1], unit[0]])
            radius = 310 if len(threats) > 1 or mode == 'withdraw' else 275
            radial = np.clip((distance - radius) / 45, -1, 1) * 9
            options = []
            for sign in (self.orbit[robot_id], -self.orbit[robot_id]):
                motion = radial * unit + sign * 11 * tangent
                point = robot.center + velocity + 4 * motion
                score = min(0, self._clearance(state, robot_id, point)) * 3
                if sign == self.orbit[robot_id]:
                    score += 15
                for enemy in self.enemy_ids:
                    if enemy != target_id and state.robots[enemy].hp > 0:
                        other = state.robots[enemy].center
                        if self._clear_line(state, point, other):
                            score -= max(0, 365 - np.linalg.norm(other - point))
                if not self._clear_line(state, point, state.robots[target_id].center):
                    score -= 35
                options.append((score, sign, motion))
            _, self.orbit[robot_id], desired = max(options, key=lambda x: x[0])
        return super()._choose_motion(state, robot_id, target_id, velocity, desired, mode, threats)

    def reset(self):
        super().reset()
        self.enemy_positions = {}

    def decode_actions(self, game_state, actions=None):
        orders = super().decode_actions(game_state, actions)
        for i, order in zip(self.robot_ids, orders.set):
            robot = game_state.robots[i]
            if robot.hp <= 0 or not order.shoot:
                continue
            # Engine applies chassis rotation after aiming and before bullet release.
            error = (order.rotate - robot.angle + 180) % 360 - 180
            target_id = self.last_decisions[i]['target']
            if abs(error) < 28 and robot.aimed_enemy == target_id:
                target = game_state.robots[target_id].center
                delta = target - robot.center
                velocity = target - self.enemy_positions.get(target_id, target)
                flight = max(1, np.ceil((np.linalg.norm(delta) - 25) / robot.bullet_speed))
                lead = delta + velocity * flight
                cross = delta[0] * lead[1] - delta[1] * lead[0]
                correction = np.degrees(np.arctan2(cross, delta @ lead))
                order.rotate = robot.angle + float(np.clip(correction, -6, 6))
        self.enemy_positions = {j: game_state.robots[j].center.copy() for j in self.enemy_ids}
        return orders
