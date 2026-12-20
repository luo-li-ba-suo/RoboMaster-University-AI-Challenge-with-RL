"""Elite v6 filters false stalls and chooses clear firing lanes within practical range."""
import numpy as np

from robomaster2D.envs.src.agents.elite_v5_enemy import My_Agent as EliteV5


class My_Agent(EliteV5):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_v6_enemy'

    def _recover(self, state, robot_id, attacked):
        history = self.history[robot_id]
        if len(history) >= history.maxlen - 1:
            position = state.robots[robot_id].center
            # Match the window v2 will see after appending the current position.
            window = list(history)[1 - history.maxlen:]
            if np.linalg.norm(position - window[0]) < 8 and any(
                    np.linalg.norm(point - position) > 30 for point in window):
                history.clear()
        return super()._recover(state, robot_id, attacked)

    def decode_actions(self, game_state, actions=None):
        orders = super().decode_actions(game_state, actions)
        for i, order in zip(self.robot_ids, orders.set):
            robot = game_state.robots[i]
            if robot.hp <= 0 or not order.shoot:
                continue
            target = self.last_decisions[i]['target']
            delta = game_state.robots[target].center - robot.center
            if delta @ delta > 400 ** 2:
                order.shoot = 0
                order.rotate = float(np.degrees(np.arctan2(delta[1], delta[0])))
        return orders

    def _target(self, state, robot_id, enemies):
        current = super()._target(state, robot_id, enemies)
        robot = state.robots[robot_id]

        def open_lane(j):
            delta = state.robots[j].center - robot.center
            return (delta @ delta < 390 ** 2
                    and self._clear_line(state, robot.center, state.robots[j].center)
                    and self._friendly_lane_clear(state, robot_id, j))

        if not open_lane(current):
            return next((j for j in enemies if j != current and open_lane(j)), current)
        return current
