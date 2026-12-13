import contextlib
import io
import unittest
import numpy as np
from elegantrl_dq.envs.env import VecEnvironments

class ReproductionTests(unittest.TestCase):

    def test_real_vector_workers_stop_and_repeated_close_is_safe(self):
        with contextlib.redirect_stdout(io.StringIO()):
            env = VecEnvironments('Robomaster-v0', 2, seed_offset=11)
        processes = list(env.processes)
        try:
            env.init(1, 0, True)
            states, infos = env.reset(evaluation=True)
            self.assertEqual(len(states), 2)
            actions = [[np.array([1, 1, 1, 0, 0]), np.array([1, 1, 1, 0, 0]), None, None] for _ in range(2)]
            _, rewards, dones, _ = env.step(actions, evaluation=True)
            self.assertEqual(len(rewards), 2)
        finally:
            env.stop()
            env.stop()
        self.assertTrue(all((not process.is_alive() for process in processes)))
