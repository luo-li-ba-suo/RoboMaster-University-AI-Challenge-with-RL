import ast
import contextlib
import importlib
import io
import subprocess
import unittest

import numpy as np
from robomaster2D.envs.options import Parameters
from robomaster2D.envs.RMUA_Env_for_RL import RMUA_Multi_agent_Env


def reference_method(name):
    source = subprocess.check_output(['git','show','d840d4d:robomaster2D/robomaster2D/envs/kernel_map.py'], text=True)
    klass = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == 'Map')
    method = next(node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name == name)
    scope = dict(importlib.import_module('robomaster2D.envs.kernel_map').__dict__)
    exec(compile(ast.Module(body=[method],type_ignores=[]),'<original-map>','exec'),scope)
    return scope[name]


class SimulatorPerfTests(unittest.TestCase):
    def test_vectorized_geometry_matches_original_across_poses_and_deaths(self):
        occupancy = reference_method('update_Astar_obstacle_set_robots')
        lidar = reference_method('update_lidar_array')
        np.random.seed(100)
        with contextlib.redirect_stdout(io.StringIO()):
            env = RMUA_Multi_agent_Env(Parameters())
        try:
            for seed in range(80):
                np.random.seed(seed)
                env.reset(evaluation=True)
                robots = env.simulator.state.robots
                world = env.simulator.map
                if seed < 8:
                    for index, robot in enumerate(robots):
                        robot.angle = [0, 45, 90, 180, -90, -45, 1e-8, 89.99999999][(seed + index) % 8]
                if seed % 3 == 0:
                    robots[seed % 4].hp = 0
                occupancy(world, robots)
                expected = [set(cells) for cells in world.Astar_obstacle_set_robots]
                world.update_Astar_obstacle_set_robots(robots)
                self.assertEqual(expected, world.Astar_obstacle_set_robots, f'occupancy seed={seed}')
                lidar(world, robots)
                expected = [robot.lidar_array.copy() for robot in robots]
                world.update_lidar_array(robots)
                for robot, before in zip(robots, expected):
                    np.testing.assert_array_equal(before, robot.lidar_array, err_msg=f'lidar seed={seed}')
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
