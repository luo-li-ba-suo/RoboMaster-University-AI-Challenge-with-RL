"""Tactical Elite with progress recovery, reachable fire goals and pressure-aware motion."""
from collections import deque
import itertools
import math

import numpy as np

from robomaster2D.envs.kernel_Astar import search
from robomaster2D.envs.src.agents.elite_v1_enemy import My_Agent as EliteV1


class My_Agent(EliteV1):
    def __init__(self, _id, options):
        super().__init__(_id, options)
        self.name = 'elite_v2_enemy'

    def reset(self):
        super().reset()
        self.history = {i: deque(maxlen=20) for i in self.robot_ids}
        self.last_hp = {}
        self.escape_until = {}
        self.escape_attempt = {i: 0 for i in self.robot_ids}
        self.last_escape = {i: -100 for i in self.robot_ids}
        self.targets = {}
        self.last_decisions = {}

    @staticmethod
    def _rectangle(state, index):
        x0, x1, y0, y1 = map(float, state.map.barriers[index])
        if state.map.barriers_pose[index]:
            cx, cy = (x0+x1)/2, (y0+y1)/2
            radius = (x1-x0)/math.sqrt(2)
            return cx-radius, cx+radius, cy-radius, cy+radius
        return x0, x1, y0, y1

    @staticmethod
    def _segment_hits_box(start, end, box):
        low, high = 0.0, 1.0
        for a, b, minimum, maximum in ((start[0], end[0], box[0], box[1]),
                                        (start[1], end[1], box[2], box[3])):
            delta = b-a
            if abs(delta) < 1e-9:
                if a < minimum or a > maximum:
                    return False
            else:
                left, right = sorted(((minimum-a)/delta, (maximum-a)/delta))
                low, high = max(low, left), min(high, right)
                if low > high:
                    return False
        return True

    def _clear_line(self, state, start, end):
        return not any(self._segment_hits_box(start, end, self._rectangle(state, j))
                       for j, mode in enumerate(state.map.barriers_mode) if not mode)

    def _friendly_lane_clear(self, state, robot_id, target_id):
        start = state.robots[robot_id].center.astype(float)
        end = state.robots[target_id].center.astype(float)
        delta = end-start
        denominator = max(float(delta @ delta), 1.0)
        for friend in self.robot_ids:
            if friend == robot_id:
                continue
            point = state.robots[friend].center.astype(float)
            fraction = float((point-start) @ delta)/denominator
            if 0.02 < fraction < 0.98 and np.linalg.norm(point-(start+fraction*delta)) < 30:
                return False
        return True

    def _can_fire(self, state, robot_id, target_id, position=None):
        start = state.robots[robot_id].center if position is None else position
        end = state.robots[target_id].center
        return np.linalg.norm(end-start) < 335 and self._clear_line(state, start, end)

    def _focus(self, state, allies, enemies):
        def score(target):
            distances = [np.linalg.norm(state.robots[i].center-state.robots[target].center) for i in allies]
            ready = sum(self._can_fire(state, i, target) for i in allies)
            return 0.75*state.robots[target].hp + 0.18*np.mean(distances) - 110*ready
        best = min(enemies, key=score)
        if self.focus in enemies and score(self.focus) <= score(best)+25:
            return self.focus
        return best

    def _target(self, state, robot_id, enemies):
        focus = self.focus
        ready = [i for i in enemies if self._can_fire(state, robot_id, i)]
        if ready and focus not in ready:
            return min(ready, key=lambda i: 0.8*state.robots[i].hp + 0.2*np.linalg.norm(state.robots[i].center-state.robots[robot_id].center))
        nearest = min(enemies, key=lambda i: np.linalg.norm(state.robots[i].center-state.robots[robot_id].center))
        if np.linalg.norm(state.robots[focus].center-state.robots[robot_id].center) > np.linalg.norm(state.robots[nearest].center-state.robots[robot_id].center)+120:
            return nearest
        return focus

    def _clearance(self, state, robot_id, point):
        clearance = min(float(point[0]), 808-float(point[0]), float(point[1]), 448-float(point[1]))-32
        for j in range(len(state.map.barriers)):
            x0, x1, y0, y1 = self._rectangle(state, j)
            dx, dy = max(x0-point[0], 0, point[0]-x1), max(y0-point[1], 0, point[1]-y1)
            clearance = min(clearance, math.hypot(dx, dy)-32)
        for other, robot in enumerate(state.robots):
            if other != robot_id:
                clearance = min(clearance, float(np.linalg.norm(robot.center-point))-66)
        return clearance

    def _fire_goal(self, state, robot_id, target_id, obstacles):
        robot, target = state.robots[robot_id], state.robots[target_id]
        scale = state.map.Astar_map_x_size/808
        base = math.atan2(robot.center[1]-target.center[1], robot.center[0]-target.center[0])
        candidates = []
        for offset in (0, .35, -.35, .7, -.7, 1.2, -1.2, math.pi):
            point = target.center + 240*np.array([math.cos(base+offset), math.sin(base+offset)])
            cell = tuple((point*scale).astype(int))
            if not (34 < point[0] < 774 and 34 < point[1] < 414) or cell in obstacles:
                continue
            if not self._clear_line(state, point, target.center):
                continue
            candidates.append((np.linalg.norm(robot.center-point), point))
        return min(candidates, key=lambda item: item[0])[1] if candidates else target.center.astype(float)

    def _approach(self, state, robot_id, target_id, obstacles):
        robot = state.robots[robot_id]
        scale = state.map.Astar_map_x_size/808
        start = tuple((robot.center*scale).astype(int))
        position = self._fire_goal(state, robot_id, target_id, obstacles)
        goal = tuple((position*scale).astype(int))
        path = self.paths.get(robot_id, [])
        if not path or goal != self.goals.get(robot_id) or self.frame % 8 == 0:
            path, _ = search(s_start=goal, goal=start, obs=obstacles, bord=state.map.bord)
            self.paths[robot_id], self.goals[robot_id] = path, goal
        if path:
            nearest = min(range(len(path)), key=lambda j: np.linalg.norm(np.subtract(path[j], start)))
            waypoint = np.asarray(path[min(nearest+2, len(path)-1)])/scale
        else:
            waypoint = position
        direction = waypoint-robot.center
        if np.linalg.norm(direction) < 8 and np.linalg.norm(state.robots[target_id].center-robot.center) > 300:
            direction = state.robots[target_id].center-robot.center
        return direction/max(np.linalg.norm(direction), 1)*10

    def _recover(self, state, robot_id, attacked):
        robot = state.robots[robot_id]
        history = self.history[robot_id]
        history.append(robot.center.copy())
        stalled = len(history) == history.maxlen and np.linalg.norm(history[-1]-history[0]) < 8
        if stalled and self.frame-self.last_escape[robot_id] > 24:
            self.last_escape[robot_id] = self.frame
            self.escape_until[robot_id] = self.frame+12
            self.escape_attempt[robot_id] += 1
            self.orbit[robot_id] *= -1
            self.paths.pop(robot_id, None)
            history.clear()
        if self.frame >= self.escape_until.get(robot_id, -1):
            return None
        candidates = []
        for i in range(8):
            angle = (i+self.escape_attempt[robot_id]) * math.pi/4
            direction = np.array([math.cos(angle), math.sin(angle)])
            future = robot.center+direction*65
            score = self._clearance(state, robot_id, future)
            if self._clearance(state, robot_id, robot.center+direction*25) < -3:
                score -= 100
            candidates.append((score, direction))
        return max(candidates, key=lambda item: item[0])[1]*10

    def _choose_motion(self, state, robot_id, target_id, velocity, desired, mode, threats):
        robot = state.robots[robot_id]
        target = state.robots[target_id]
        preferred_range = 285 if mode == 'withdraw' else 240
        initial_clearance = self._clearance(state, robot_id, robot.center)
        candidates = []
        for action in itertools.product((-1, 0, 1), repeat=2):
            point, speed = robot.center.astype(float).copy(), velocity.copy()
            cost = 0.0
            for horizon in range(3):
                speed = self._advance_velocity(speed, action, robot.speed_acceleration, robot.drag_acceleration, robot.speed_max)
                intermediate = point+np.array([speed[0],0.0])
                point += speed
                clearance = min(self._clearance(state, robot_id, point), self._clearance(state, robot_id, intermediate))
                if clearance < 0:
                    cost += 90*max(0, -clearance)/(horizon+1)
                    if clearance < initial_clearance-1:
                        cost += 500/(horizon+1)
            score = -float(np.sum((speed-desired)**2))-cost
            if mode in ('combat', 'withdraw'):
                distance = float(np.linalg.norm(target.center-point))
                score -= 0.018*(distance-preferred_range)**2
                for enemy in threats:
                    delta = state.robots[enemy].center-robot.center
                    unit = delta/max(np.linalg.norm(delta),1)
                    lateral = abs(float((point-robot.center) @ np.array([-unit[1],unit[0]])))
                    score += min(lateral,25)*1.4
                    if mode == 'withdraw':
                        score += min(float(np.linalg.norm(state.robots[enemy].center-point)),350)*0.6
            candidates.append((score,action))
        return max(candidates,key=lambda item:item[0])[1]

    def decode_actions(self, game_state, actions=None):
        self.orders.reset()
        allies=[i for i in self.robot_ids if game_state.robots[i].hp>0]
        enemies=[i for i in self.enemy_ids if game_state.robots[i].hp>0]
        if not allies or not enemies:
            return self.orders
        self.focus=self._focus(game_state,allies,enemies)
        game_state.map.init_Astar_obstacle_set()
        game_state.map.update_Astar_obstacle_set_robots(game_state.robots)
        for index,robot_id in enumerate(self.robot_ids):
            if robot_id not in allies: continue
            robot=game_state.robots[robot_id]
            target_id=self._target(game_state,robot_id,enemies)
            target=game_state.robots[target_id]
            delta=target.center-robot.center
            distance=max(np.linalg.norm(delta),1)
            unit=delta/distance
            threats=[i for i in enemies if self._can_fire(game_state,i,robot_id)]
            attacked=robot.hp<self.last_hp.get(robot_id,robot.hp)
            velocity=np.clip(robot.center-self.previous.get(robot_id,robot.center),-robot.speed_max,robot.speed_max)
            recovery=self._recover(game_state,robot_id,attacked)
            unsupported=not any(i!=robot_id and self._can_fire(game_state,i,target_id) for i in allies)
            withdraw=robot.hp<=80 and target.hp>80 and (len(threats)>1 or unsupported)
            if recovery is not None:
                mode,desired='escape',recovery
            elif self._can_fire(game_state,robot_id,target_id) or (attacked and distance<400):
                mode='withdraw' if withdraw else 'combat'
                radial=np.clip((distance-(285 if withdraw else 240))/55,-1,1)*8
                tangent=np.array([-unit[1],unit[0]])*self.orbit[robot_id]
                desired=np.clip(radial*unit+10*tangent,-robot.speed_max,robot.speed_max)
            else:
                mode='approach'
                desired=self._approach(game_state,robot_id,target_id,game_state.map.get_Astar_obstacle_set(robot_id))
            move=self._choose_motion(game_state,robot_id,target_id,velocity,desired,mode,threats)
            order=self.orders.set[index]
            order.x,order.y=move
            facing=min(threats,key=lambda i:np.linalg.norm(game_state.robots[i].center-robot.center)) if len(threats)>1 else target_id
            facing_delta=game_state.robots[facing].center-robot.center
            order.rotate=float(np.degrees(np.arctan2(facing_delta[1],facing_delta[0])))
            order.rotate_target_mode=True
            order.move_along_the_axis=True
            order.auto_rotate=True
            order.shoot_target_enemy=self.enemy_ids.index(target_id)
            order.shoot=int(robot.aimed_enemy is not None and self._clear_line(game_state,robot.center,target.center)
                            and self._friendly_lane_clear(game_state,robot_id,target_id))
            self.previous[robot_id]=robot.center.copy()
            self.last_hp[robot_id]=robot.hp
            self.last_decisions[robot_id]={'mode':mode,'target':target_id,'threats':len(threats),'escape_attempts':self.escape_attempt[robot_id]}
        self.frame+=1
        return self.orders
