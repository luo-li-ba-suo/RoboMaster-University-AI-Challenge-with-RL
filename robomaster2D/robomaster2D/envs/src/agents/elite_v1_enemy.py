"""Coordinated rule-based opponent using the original game's control limits.

Uses the same map, robot positions/HP and visibility as handcrafted_enemy.
Does not inspect the policy, future actions, or change simulation state.
"""
import itertools
import numpy as np

from robomaster2D.envs.src.agents_base import Base_Agent
from robomaster2D.envs.kernel_Astar import search


class My_Agent(Base_Agent):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_v1_enemy'
        self.reset()

    def reset(self):
        self.frame = 0
        self.focus = None
        self.previous = {}
        self.paths = {}
        self.goals = {}
        self.orbit = {robot_id: (1 if i % 2 == 0 else -1) for i, robot_id in enumerate(self.robot_ids)}

    @staticmethod
    def choose_focus(state, allies, enemies, previous=None):
        def score(enemy):
            target = state.robots[enemy]
            distance = np.mean([np.linalg.norm(state.robots[i].center - target.center) for i in allies])
            visible = sum(bool(state.camera_vision[i, enemy]) for i in allies)
            return 0.8 * target.hp + 0.22 * distance - 65 * visible
        selected = min(enemies, key=score)
        if previous in enemies and score(previous) <= score(selected) + 25:
            return previous
        return selected

    @staticmethod
    def _advance_velocity(velocity, action, acceleration, drag, maximum):
        result = velocity.copy()
        for axis in range(2):
            if action[axis]:
                result[axis] += action[axis] * acceleration
            else:
                result[axis] = np.sign(result[axis]) * max(0, abs(result[axis]) - drag)
        return np.clip(result, -maximum, maximum)

    def _navigate(self, state, robot_id, target_id, obstacle_set):
        scale = state.map.Astar_map_x_size / 808
        start = tuple((state.robots[robot_id].center * scale).astype(int))
        goal = tuple((state.robots[target_id].center * scale).astype(int))
        old_goal = self.goals.get(robot_id)
        path = self.paths.get(robot_id, [])
        if not path or old_goal is None or np.linalg.norm(np.subtract(goal, old_goal)) >= 3 or self.frame % 6 == 0:
            path, _ = search(s_start=goal, goal=start, obs=obstacle_set, bord=state.map.bord)
            self.paths[robot_id] = path
            self.goals[robot_id] = goal
        if path:
            nearest = min(range(len(path)), key=lambda j: np.linalg.norm(np.subtract(path[j], start)))
            waypoint = np.asarray(path[min(nearest + 3, len(path) - 1)]) / scale
            direction = waypoint - state.robots[robot_id].center
        else:
            direction = state.robots[target_id].center - state.robots[robot_id].center
        return 10 * direction / max(np.linalg.norm(direction), 1)

    def _movement(self, state, robot_id, target_id, velocity, obstacle_set):
        robot = state.robots[robot_id]
        delta = state.robots[target_id].center - robot.center
        distance = max(np.linalg.norm(delta), 1)
        unit = delta / distance
        visible = bool(state.camera_vision[robot_id, target_id])
        if visible and distance < 310:
            radial = np.clip((distance - 215) / 55, -1, 1) * 8
            tangent = np.array([-unit[1], unit[0]]) * self.orbit[robot_id]
            desired = np.clip(radial * unit + 8 * tangent, -robot.speed_max, robot.speed_max)
        else:
            desired = self._navigate(state, robot_id, target_id, obstacle_set)
        scale = state.map.Astar_map_x_size / 808
        candidates = []
        for action in itertools.product((-1, 0, 1), repeat=2):
            position = robot.center.astype(float).copy()
            predicted_velocity = velocity.copy()
            penalty = 0.0
            for horizon in range(3):
                predicted_velocity = self._advance_velocity(predicted_velocity, action, robot.speed_acceleration, robot.drag_acceleration, robot.speed_max)
                position += predicted_velocity
                cell = tuple((position * scale).astype(int))
                if cell in obstacle_set or not (28 < position[0] < 780 and 28 < position[1] < 420):
                    penalty += 1500 / (horizon + 1)
            score = -np.sum((predicted_velocity - desired) ** 2) - penalty
            if visible and distance < 310:
                predicted_distance = np.linalg.norm(state.robots[target_id].center - position)
                score -= 0.025 * (predicted_distance - 215) ** 2
            candidates.append((score, action))
        return max(candidates, key=lambda item: item[0])[1]

    def decode_actions(self, game_state, actions=None):
        self.orders.reset()
        allies = [i for i in self.robot_ids if game_state.robots[i].hp > 0]
        enemies = [i for i in self.enemy_ids if game_state.robots[i].hp > 0]
        if not allies or not enemies:
            return self.orders
        self.focus = self.choose_focus(game_state, allies, enemies, self.focus)
        game_state.map.init_Astar_obstacle_set()
        game_state.map.update_Astar_obstacle_set_robots(game_state.robots)
        for index, robot_id in enumerate(self.robot_ids):
            if robot_id not in allies:
                continue
            robot = game_state.robots[robot_id]
            target = self.focus
            nearest = min(enemies, key=lambda enemy: np.linalg.norm(robot.center - game_state.robots[enemy].center))
            if (np.linalg.norm(robot.center - game_state.robots[target].center) >
                    np.linalg.norm(robot.center - game_state.robots[nearest].center) + 150):
                target = nearest
            velocity = np.clip(robot.center - self.previous.get(robot_id, robot.center), -robot.speed_max, robot.speed_max)
            obstacles = game_state.map.get_Astar_obstacle_set(robot_id)
            move = self._movement(game_state, robot_id, target, velocity, obstacles)
            order = self.orders.set[index]
            order.x, order.y = move
            direction = game_state.robots[target].center - robot.center
            order.rotate = float(np.degrees(np.arctan2(direction[1], direction[0])))
            order.rotate_target_mode = True
            order.move_along_the_axis = True
            order.auto_rotate = True
            order.shoot_target_enemy = self.enemy_ids.index(target)
            order.shoot = int(robot.aimed_enemy is not None)
            self.previous[robot_id] = robot.center.copy()
        self.frame += 1
        return self.orders
