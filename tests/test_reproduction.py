import contextlib
import io
import types
import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from elegantrl_dq.agents.AgentPPO import MultiEnvDiscretePPO, recurrent_minibatches
from elegantrl_dq.envs.env import VecEnvironments


class ThreeStepEpisodes:
    env_num = 1

    def reset(self, evaluation=False):
        self.steps = 0
        return self.observation(), [{'trainers_': [0], 'testers_': []}]

    def observation(self):
        return [[[np.zeros(2)]]]

    def display_characters(self, message):
        pass

    def step(self, actions, **kwargs):
        self.steps += 1
        done = self.steps % 3 == 0
        info = {
            'trainers_': [0], 'testers_': [], 'robots_being_killed_': [],
            'reward_record_': {0: {'damage': 1.0}},
        }
        if done:
            info.update(win=1, fail=0, win_rate=1.0, draw_rate=0.0)
        return self.observation(), [[1.0]], [done], [info]


class ReproductionTests(unittest.TestCase):
    def test_saving_does_not_restore_stale_critic_optimizer(self):
        agent = MultiEnvDiscretePPO()
        agent.if_share_network = False
        agent.act = torch.nn.Linear(2, 2)
        agent.cri = torch.nn.Linear(2, 1)
        agent.act_optimizer = torch.optim.Adam(agent.act.parameters())
        agent.cri_optimizer = torch.optim.Adam(agent.cri.parameters())
        with tempfile.TemporaryDirectory() as folder:
            for step in range(2):
                agent.cri_optimizer.zero_grad()
                agent.cri(torch.ones(1, 2)).sum().backward()
                agent.cri_optimizer.step()
                if step == 0:
                    torch.save(agent.cri_optimizer.state_dict(), Path(folder) / 'critic_optimizer.pth')
            agent.save_load_model(folder, if_save=True)
            self.assertTrue(all(int(state['step']) == 2 for state in agent.cri_optimizer.state.values()))

    def test_recurrent_minibatches_cover_each_sequence_without_overlap(self):
        indices = np.random.default_rng(7).permutation(8192)
        batches = list(recurrent_minibatches(indices, 8192, 8))
        self.assertEqual(len(batches), 8)
        np.testing.assert_array_equal(np.concatenate(batches), indices)
        with self.assertRaises(ValueError):
            list(recurrent_minibatches(indices, 255, 8))

    def test_lstm_memory_survives_steps_and_resets_between_episodes(self):
        agent = MultiEnvDiscretePPO()
        agent.device = torch.device('cpu')
        agent.if_use_cnn = False
        agent.if_use_rnn = True
        agent.stochastic_policy_or_deterministic = False
        agent.rnn_hidden_size = 4
        agent.state_dim = 2
        agent.total_trainers_envs = [[0]]
        agent.total_testers_envs = [[]]
        agent.eval_times = 2
        agent.gamma = 0.998
        seen = []

        def predict(self, state, enemy=False):
            seen.append(float(state['rnn'][0][0, 0]))
            return np.zeros((1, 5), dtype=int), [value + 1 for value in state['rnn']]

        agent.select_deterministic_action = types.MethodType(predict, agent)
        with contextlib.redirect_stdout(io.StringIO()):
            agent.evaluate(ThreeStepEpisodes(), if_save=False)
        self.assertEqual(seen, [0.0, 1.0, 2.0, 0.0, 1.0, 2.0])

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
        self.assertTrue(all(not process.is_alive() for process in processes))


if __name__ == '__main__':
    unittest.main()
